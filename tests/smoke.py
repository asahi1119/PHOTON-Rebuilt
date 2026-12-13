"""Exercise the portable route on synthetic Llama and Qwen2 models."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from gguf import GGUFReader, GGUFWriter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from converter import DEFAULT_WORKER, auto_corpus, digest
from calibration_data import encode_examples
from bundle import MAGIC, inspect, resolve
from photon import render_request
from gpu import arguments as gpu_arguments
from gpu import require_gpu


def test_gpu_arguments():
    from types import SimpleNamespace
    empty=SimpleNamespace(gpu_layers=None,split_mode=None,main_gpu=None,tensor_split=None)
    assert gpu_arguments(empty)==[]
    full=SimpleNamespace(gpu_layers=20,split_mode="layer",main_gpu=1,tensor_split="1,2")
    assert gpu_arguments(full)==["--gpu-layers","20","--split-mode","layer",
                                 "--main-gpu","1","--tensor-split","1,2"]
    zero=SimpleNamespace(gpu_layers=0,split_mode=None,main_gpu=None,tensor_split=None)
    assert gpu_arguments(zero)==["--gpu-layers","0"]
    class Parser:
        def error(self,message):
            raise ValueError(message)
    cpu=SimpleNamespace(device="cpu",gpu_layers=20,split_mode=None,main_gpu=None,
                        tensor_split=None)
    try:
        require_gpu(Parser(),cpu)
    except ValueError as error:
        assert str(error)=="GPU options require --device cuda or --device gpu"
    else:
        raise AssertionError("GPU options were accepted for CPU inference")
    cuda=SimpleNamespace(device="cuda",gpu_layers=20,split_mode=None,main_gpu=None,
                         tensor_split=None)
    require_gpu(Parser(),cuda)
    gpu=SimpleNamespace(device="gpu",gpu_layers=20,split_mode=None,main_gpu=None,
                        tensor_split=None)
    require_gpu(Parser(),gpu)
    for invalid in (dict(gpu_layers=1001),dict(main_gpu=-1),
                    dict(tensor_split="1,,2"),dict(tensor_split="0,0")):
        values=dict(device="cuda",gpu_layers=None,split_mode=None,main_gpu=None,
                    tensor_split=None)
        values.update(invalid)
        bad=SimpleNamespace(**values)
        try:
            require_gpu(Parser(),bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid GPU option was accepted: {invalid}")


def test_devices_command():
    from types import SimpleNamespace
    from unittest.mock import patch
    import photon
    worker=ROOT/"photon-worker"
    with patch.object(photon.subprocess,"run") as run:
        run.return_value=SimpleNamespace(returncode=0)
        assert photon.devices_command(["--worker",str(worker)])==0
    assert run.call_args.args[0]==[str(worker.resolve()),"devices"]


def write(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def model(path,architecture,split=False,context=1024):
    builder=GGUFWriter(path,architecture,split_max_tensors=5 if split else 0,small_first_shard=split)
    width=32
    head=16
    ffn=64
    tokens=["<unk>","<s>","</s>"] + [f"<0x{i:02X}>" for i in range(256)] + ["▁"]
    size=len(tokens)
    builder.add_context_length(context)
    builder.add_embedding_length(width)
    builder.add_block_count(1)
    builder.add_feed_forward_length(ffn)
    builder.add_head_count(2)
    builder.add_head_count_kv(2)
    builder.add_rope_dimension_count(head)
    if architecture=="qwen2vl":
        builder.add_rope_dimension_sections([2,3,3,0])
    builder.add_rope_freq_base(10000)
    builder.add_layer_norm_rms_eps(1e-5)
    builder.add_tokenizer_model("llama")
    builder.add_token_list(tokens)
    builder.add_token_scores([0.0]*size)
    builder.add_token_types([2,3,3]+[6]*256+[1])
    builder.add_unk_token_id(0)
    builder.add_bos_token_id(1)
    builder.add_eos_token_id(2)
    builder.add_add_bos_token(True)
    if architecture=="qwen2":
        builder.add_chat_template(
            "{% if reasoning_effort is defined and reasoning_effort is not none and reasoning_effort != 'off' %}"
            "{{ raise_exception('unsupported reasoning effort') }}{% endif %}"
            "{% for message in messages %}{{ message.content }}\n{% endfor %}")
    # Use a stronger attention signal in the multi-axis text-position check.
    scale=0.2 if architecture=="qwen2vl" else 0.025
    rng=np.random.default_rng(7)
    for name,shape in {
        "token_embd.weight":(size,width),"output.weight":(size,width),
        "blk.0.attn_q.weight":(width,width),"blk.0.attn_k.weight":(width,width),
        "blk.0.attn_v.weight":(width,width),"blk.0.attn_output.weight":(width,width),
        "blk.0.ffn_gate.weight":(ffn,width),"blk.0.ffn_up.weight":(ffn,width),
        "blk.0.ffn_down.weight":(width,ffn),
    }.items():
        builder.add_tensor(name,rng.normal(0,scale,shape).astype(np.float32))
    for name in ("output_norm.weight","blk.0.attn_norm.weight","blk.0.ffn_norm.weight"):
        builder.add_tensor(name,np.ones(width,dtype=np.float32))
    if architecture=="qwen2":
        for name in ("attn_q.bias","attn_k.bias","attn_v.bias"):
            builder.add_tensor("blk.0."+name,np.zeros(width,dtype=np.float32))
    write(builder)


def test_sidecar(source,path):
    # This fixture tests loading and hierarchy execution. The values are
    # synthetic and provide no evidence about trained-model quality.
    writer=GGUFWriter(path,"photon_hiergen")
    writer.add_string("photon.source_sha256",digest(source))
    for name,value in {"chunk_size":8,"prompt_tail_tokens":4,"prefix_tokens":2,
                       "rank":2,"training_steps":1}.items():
        writer.add_uint32("photon."+name,value)
    values={
        "chunk_weights":np.full(8,1/8,dtype=np.float32),
        "chunk_down":np.zeros((2,128),dtype=np.float32),
        "chunk_up":np.zeros((32,2),dtype=np.float32),
        "converter_down":np.zeros((2,32),dtype=np.float32),
        "converter_up":np.zeros((64,2),dtype=np.float32),
        "converter_gate":np.ones((2,32),dtype=np.float32),
        "converter_bias":np.zeros((2,32),dtype=np.float32),
        "embedding_rms":np.array([.025],dtype=np.float32),
    }
    for key,value in values.items():
        writer.add_tensor("photon."+key,value)
    write(writer)


def check_calibrated(packaged,cache):
    calibration=packaged["calibration"]
    assert np.isfinite(calibration["validation_nll_initial"])
    assert np.isfinite(calibration["validation_nll_final"])
    assert calibration["validation_nll_final"]<=calibration["validation_nll_initial"]
    sidecar=GGUFReader(next(cache.glob("*/hierarchy.gguf")))
    tensors={tensor.name:tensor.data for tensor in sidecar.tensors}
    for data in tensors.values():
        assert np.isfinite(data).all()
    weights=tensors["photon.chunk_weights"]
    assert (weights>=0).all() and abs(float(weights.sum(dtype=np.float64))-1.0)<1e-4
    assert float(tensors["photon.embedding_rms"].reshape(-1)[0])>0
    assert (tensors["photon.converter_gate"]>=0).all()


def cmd(*args,input=None,success=True):
    # The worker writes UTF-8 JSON, including text from synthetic models.
    p=subprocess.run([sys.executable,str(ROOT/"converter.py"),*map(str,args)],input=input,
                     encoding="utf-8",errors="replace",capture_output=True,timeout=45)
    assert (p.returncode==0)==success,(p.stdout,p.stderr)
    return p


def main():
    test_gpu_arguments()
    test_devices_command()
    with tempfile.TemporaryDirectory() as temporary:
        directory=Path(temporary)
        mrope=directory/"qwen2vl.gguf"
        model(mrope,"qwen2vl")
        probe=subprocess.run([DEFAULT_WORKER,"check-portable",mrope],
                             capture_output=True,text=True,check=True,timeout=45)
        assert json.loads(probe.stdout)["embedding_interface"]=="direct"
        cases={}
        for architecture in ("llama","qwen2"):
            case=directory/architecture
            case.mkdir()
            source=case/"base.gguf"
            sidecar=case/"extra.gguf"
            bundle=case/"model.photon"
            # A short context exercises tokenizer-aware sizing of the automatic corpus.
            model(source,architecture,context=128 if architecture=="qwen2" else 2048)
            test_sidecar(source,sidecar)
            assert json.loads(cmd("inspect",source).stdout)["architecture"]==architecture
            cmd("convert",source,bundle)
            with bundle.open("rb") as stream:
                original=inspect(stream)[0]["runtime"]
            assert original["source"]["architecture"]==architecture
            prompt="Read this inventory note and state which package arrived."
            if architecture=="llama":
                prompt*=24  # Cross a full batch of 128 coarse states.
            output=json.loads(cmd("run",bundle,"--max-tokens",4,
                "--bundle-cache",case/"cache",
                input=prompt).stdout)
            assert output["mode"]=="hiergen" and output["prefill_chunks"]>1
            if architecture=="llama":
                assert output["prefill_chunks"]>128
            assert len(output["tokens"])>0
            hierarchy=original["hierarchy"]
            assert hierarchy["request_tokens"]==32 and hierarchy["retrieval_tokens"]==32
            assert 0<output["request_tokens"]<=32
            cmd("convert",source,bundle,success=False)
            auto=case/"autopack"
            source_without_weights=case/"calibration-input"
            source_without_weights.mkdir()
            auto_source=source_without_weights/source.name
            auto_source.write_bytes(source.read_bytes())
            launch=[sys.executable,str(ROOT/"shino-engine"),str(auto_source),"--output-dir",str(auto)]
            result=subprocess.run(launch,text=True,capture_output=True,timeout=120,check=True)
            packed=Path(result.stdout.strip())
            with packed.open("rb") as stream:
                assert stream.read(8)==MAGIC
                stream.seek(0)
                packaged=inspect(stream)[0]["runtime"]
            assert packaged["calibration"]["train_examples"]==8
            assert packaged["calibration"]["validation_examples"]==4
            assert "Shino Engine>" not in result.stdout
            assert list(auto.resolve().iterdir())==[packed]
            cache=auto/"unpacked"
            chat=[sys.executable,str(ROOT/"shino-engine"),"chat"]
            p=subprocess.run([*chat,str(packed),
                "--bundle-cache",str(cache),"--prompt","Read the document.","--max-tokens","4"],
                text=True,capture_output=True,timeout=60,check=True)
            assert "Shino Engine>" in p.stdout
            check_calibrated(packaged,cache)
            legacy=case/"model.json"
            legacy.write_text(json.dumps(original))
            for invalid in (source,legacy):
                refused=subprocess.run([*chat,str(invalid),"--prompt","test"],
                                       text=True,capture_output=True,timeout=20)
                assert refused.returncode!=0 and "must be a .photon file" in refused.stderr
                assert "must be a .photon file" in cmd("run",invalid,success=False).stderr
            impersonator=case/"legacy.photon"
            impersonator.write_bytes(legacy.read_bytes())
            assert "invalid PHOTON" in cmd("run",impersonator,success=False).stderr
            bad=auto/"corrupt.photon"
            data=packed.read_bytes()
            bad.write_bytes(data[:-1]+bytes([data[-1]^1]))
            damaged=subprocess.run([*chat,str(bad),
                "--bundle-cache",str(auto/"corrupt-cache"),"--prompt","test"],
                text=True,capture_output=True,timeout=20)
            assert damaged.returncode!=0 and "fingerprint mismatch" in damaged.stderr
            cached=next(cache.glob("*/base.gguf"))
            with cached.open("ab") as stream:
                stream.write(b"corrupt")
            assert "cached PHOTON payload fingerprint mismatch" in cmd(
                "run",packed,"--bundle-cache",cache,success=False).stderr
            cases[architecture]=(source,sidecar,bundle)
            print(architecture,original["compatibility"],output["prefill_chunks"])
        source,_,bundle=cases["llama"]
        split=directory/"split"
        split.mkdir()
        model(split/"split.gguf","llama",split=True)
        shards=sorted(split.glob("*.gguf"))
        assert len(shards)>2 and len(GGUFReader(shards[0]).tensors)==0
        split_layout=json.loads(cmd("inspect",shards[-1]).stdout)
        assert split_layout["shards"]==len(shards) and split_layout["embedding_shape"]==[32,260]
        packed=split/"native.photon"
        cmd("convert",shards[-1],packed,"--calibration-backend","native","--steps","1",
            "--calibration-max-tokens","128")
        cache=split/"cache"
        result=json.loads(cmd("run",packed,"--bundle-cache",cache,"--max-tokens","4",
                              input="Read the inventory and confirm the package code. "*16).stdout)
        assert result["mode"]=="hiergen" and result["prefill_chunks"]>1 and result["tokens"]
        merged=GGUFReader(next(cache.glob("*/base.gguf")))
        original_tensors={tensor.name:tensor for tensor in GGUFReader(source).tensors}
        assert len(merged.tensors)==len(original_tensors) and merged.get_field("split.count") is None
        for tensor in merged.tensors:
            original=original_tensors[tensor.name]
            assert tensor.tensor_type==original.tensor_type and np.array_equal(tensor.data, original.data)
        del merged,original_tensors,tensor,original  # Release the GGUF mappings before Windows deletes them.
        with packed.open("rb") as stream:
            native_runtime=inspect(stream)[0]["runtime"]
        assert native_runtime["calibration"]["backend"]=="native"
        assert native_runtime["hierarchy"]["retrieval_tokens"]==32
        check_calibrated(native_runtime,cache)
        packed_ret0=split/"native-ret0.photon"
        cmd("convert",shards[-1],packed_ret0,"--calibration-backend","native","--steps","1","--retrieval-tokens","0")
        with packed_ret0.open("rb") as stream:
            assert inspect(stream)[0]["runtime"]["hierarchy"]["retrieval_tokens"]==0
        shards[1].unlink()
        assert "missing GGUF shard" in cmd("inspect",shards[0],success=False).stderr
        wrong=cases["qwen2"][1]
        result=cmd("convert",source,directory/"wrong.photon","--sidecar",wrong,success=False)
        assert "SHA-256" in result.stderr and not (directory/"wrong.photon").exists()
        assert "must end in .photon" in cmd("convert",source,directory/"legacy.json",success=False).stderr
        with source.open("ab") as stream:
            stream.write(b"changed")
        assert cmd("run",bundle,"--bundle-cache",directory/"self-contained",
                   input="Read the document.").returncode==0
        encoder=directory/"encoder.gguf"
        writer=GGUFWriter(encoder,"clip")
        writer.add_tensor("vision.weight",np.ones((2,2),dtype=np.float32))
        write(writer)
        assert json.loads(cmd("inspect",encoder).stdout)["architecture"]=="clip"
        cmd("convert",encoder,directory/"encoder.photon",success=False)
        assert not (directory/"encoder.photon").exists()
        check_recall_and_autocorpus(directory)


def word_model(path,architecture="qwen2",context=2048):
    builder=GGUFWriter(path,architecture)
    width,head,ffn=32,16,64
    words=[
        "user","assistant","model","system",
        "Record","Draft","Final","Status","Item","Note","Log","Entry",
        "Question","Answer","Summary","Report","Please",
        "alpha","beta","gamma","delta","omega","falcon","zephyr","quartz",
        "package","code","active","verified","batch","ready","depot","east",
        "review","complete","check","passed","archive","synced","routine",
        "exclude","draft","primary","secondary","beacon","signal","token",
        "state","confirm","report","using","only","value","values",
        "from","the","and","for","with","details","about","status","summary",
        "412","789","111","TX-409","RX-882",
    ]
    specials=[
        "<|message_user|>","<|message_model|>","<|message_tool|>","<|end_message|>","<|content_text|>",
        "<|im_start|>","<|im_end|>",
        "<|start_header_id|>","<|end_header_id|>","<|eot_id|>",
        "<start_of_turn>","<end_of_turn>",
    ]
    tokens=["<unk>","<s>","</s>"]+[f"<0x{i:02X}>" for i in range(256)]
    types=[2,3,3]+[6]*256
    scores=[0.0,0.0,0.0]+[-100.0]*256
    seen=set(tokens)
    def add(tok,typ,score):
        if tok not in seen:
            seen.add(tok);tokens.append(tok);types.append(typ);scores.append(score)
    add("▁",1,-10.0)
    for ch in [chr(c) for c in range(33,127)]+["\n"]:
        add(ch,1,-10.0)
    for sp in specials:
        add(sp,3,0.0)
    for word in words:
        for base in (word,"▁"+word):
            for k in range(2,len(base)+1):
                add(base[:k],1,-5.0+0.1*k)
    size=len(tokens)
    builder.add_context_length(context)
    builder.add_embedding_length(width)
    builder.add_block_count(1)
    builder.add_feed_forward_length(ffn)
    builder.add_head_count(2)
    builder.add_head_count_kv(2)
    builder.add_rope_dimension_count(head)
    builder.add_rope_freq_base(10000)
    builder.add_layer_norm_rms_eps(1e-5)
    builder.add_tokenizer_model("llama")
    builder.add_token_list(tokens)
    builder.add_token_scores(scores)
    builder.add_token_types(types)
    builder.add_unk_token_id(0)
    builder.add_bos_token_id(1)
    builder.add_eos_token_id(2)
    builder.add_add_bos_token(True)
    rng=np.random.default_rng(7)
    out=rng.normal(0,.025,(size,width)).astype(np.float32)
    out[2]=0.0  # Keep EOS logit at 0 while non-EOS logits span +-e_i so rollover runs.
    for i in range(width):
        out[260+i]=0.0;out[260+i,i]=1.0
        out[260+width+i]=0.0;out[260+width+i,i]=-1.0
    for name,shape in {
        "token_embd.weight":(size,width),
        "blk.0.attn_q.weight":(width,width),"blk.0.attn_k.weight":(width,width),
        "blk.0.attn_v.weight":(width,width),"blk.0.attn_output.weight":(width,width),
        "blk.0.ffn_gate.weight":(ffn,width),"blk.0.ffn_up.weight":(ffn,width),
        "blk.0.ffn_down.weight":(width,ffn),
    }.items():
        builder.add_tensor(name,rng.normal(0,.025,shape).astype(np.float32))
    builder.add_tensor("output.weight",out)
    for name in ("output_norm.weight","blk.0.attn_norm.weight","blk.0.ffn_norm.weight"):
        builder.add_tensor(name,np.ones(width,dtype=np.float32))
    if architecture=="qwen2":
        for name in ("attn_q.bias","attn_k.bias","attn_v.bias"):
            builder.add_tensor("blk.0."+name,np.zeros(width,dtype=np.float32))
    write(builder)


def check_recall_and_autocorpus(directory):
    case=directory/"recall"
    case.mkdir()
    source=case/"words.gguf"
    sidecar=case/"sidecar.gguf"
    bundle=case/"words.photon"
    word_model(source,"qwen2",context=2048)

    # 1. Verify diversified auto_corpus(): 8 train / 4 val, disjoint, fits bounds,
    #    covers start / middle / late archive positions and varied templates.
    ac_dir=case/"autocorpus"
    ac_dir.mkdir()
    train_path,val_path=auto_corpus(ac_dir,64,1024,DEFAULT_WORKER,source)
    train_rows=[json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    val_rows=[json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines()]
    assert len(train_rows)==8 and len(val_rows)==4
    assert not ({r["prompt"] for r in train_rows}&{r["prompt"] for r in val_rows})
    for split in (train_rows,val_rows):
        encoded=encode_examples(DEFAULT_WORKER,source,split)
        assert all(64<=row["prompt_tokens"]<len(row["ids"])<=1024 for row in encoded)
        positions=[r["prompt"].index(r["response"].split(".")[0])/len(r["prompt"]) for r in split]
        assert any(p<0.2 for p in positions),positions
        assert any(0.3<=p<=0.6 for p in positions),positions
        assert any(p>0.6 for p in positions),positions
    templates={r["prompt"].splitlines()[-2] for r in train_rows+val_rows}
    assert len(templates)==3,templates

    # 2. Verify PromptRecall across stride-4 tail edge, ChatML, Llama-3, Gemma,
    #    plain-text QA/paragraph prompts, and Inkling backward compatibility.
    writer=GGUFWriter(sidecar,"photon_hiergen")
    writer.add_string("photon.source_sha256",digest(source))
    for name,value in {"chunk_size":32,"prompt_tail_tokens":16,"prefix_tokens":2,
                       "rank":2,"training_steps":1}.items():
        writer.add_uint32("photon."+name,value)
    for key,value in {
        "chunk_weights":np.full(32,1/32,dtype=np.float32),
        "chunk_down":np.zeros((2,128),dtype=np.float32),
        "chunk_up":np.zeros((32,2),dtype=np.float32),
        "converter_down":np.zeros((2,32),dtype=np.float32),
        "converter_up":np.zeros((64,2),dtype=np.float32),
        "converter_gate":np.ones((2,32),dtype=np.float32),
        "converter_bias":np.zeros((2,32),dtype=np.float32),
        "embedding_rms":np.array([.025],dtype=np.float32),
    }.items():
        writer.add_tensor("photon."+key,value)
    write(writer)
    cmd("convert",source,bundle,"--sidecar",sidecar,"--retrieval-tokens","32")

    def run_recall(text,max_tokens=4):
        return json.loads(cmd("run",bundle,"--bundle-cache",case/"cache",
                              "--max-tokens",max_tokens,input=text).stdout)

    # Stride-4 tail-window edge: needle sits at archive end where (archive - 32) % 4 != 0.
    stride_prompt="Item "*31+"quartz 412\n"+"alpha "*11+"beta quartz?\n"
    r_stride=run_recall(stride_prompt)
    assert r_stride["copied_archive_tokens"]>0,r_stride

    filler="Item routine review complete.\n"*12
    long_instruction=(
        "State quartz and confirm with only verified status details from the summary report "
        "check passed depot east ready primary secondary beacon signal token gamma delta omega alpha beta."
    )
    for label,prompt in (
        ("chatml",f"<|im_start|>user\nNote: quartz 412.\n{filler}{long_instruction}<|im_end|>\n<|im_start|>assistant\n"),
        ("llama3",f"<|start_header_id|>user<|end_header_id|>\n\nNote: quartz 412.\n{filler}{long_instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
        ("gemma",f"<start_of_turn>user\nNote: quartz 412.\n{filler}{long_instruction}<end_of_turn>\n<start_of_turn>model\n"),
        ("gemma4",f"<|turn>user\nNote: quartz 412.\n{filler}{long_instruction}<turn|>\n<|turn>model\n"),
        ("plain_qa",f"Note: quartz 412.\n{filler}Question: {long_instruction} using value values.\nAnswer:\n"),
        ("plain_para",f"Note: quartz 412.\n{filler}\n{long_instruction} using value values.\n"),
    ):
        res=run_recall(prompt)
        assert res["copied_archive_tokens"]>0,(label,res)

    # Multi-record selection + exclusion + chunk-rollover instruction retention.
    multi_body=(
        "Draft: falcon code 111.\n"
        "Final: falcon code 412 and beacon TX-409.\n"
        f"{filler}"
        "Report: zephyr code 789 and signal RX-882.\n"
        f"{filler}"
    )
    multi_q="Please exclude draft and report details about falcon TX-409 and zephyr RX-882."
    for label,prompt in (
        ("inkling",f"<|message_user|>{multi_body}{multi_q}<|end_message|><|message_model|><|content_text|>"),
        ("chatml",f"<|im_start|>user\n{multi_body}{multi_q}<|im_end|>\n<|im_start|>assistant\n"),
        ("llama3",f"<|start_header_id|>user<|end_header_id|>\n\n{multi_body}{multi_q}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
        ("gemma",f"<start_of_turn>user\n{multi_body}{multi_q}<end_of_turn>\n<start_of_turn>model\n"),
        ("plain",f"{multi_body}Question: {multi_q}\nAnswer:\n"),
    ):
        res=run_recall(prompt,max_tokens=64)
        assert res["copied_archive_tokens"]>0,(label,res)
        assert res["global_positions"]>res["prefill_chunks"],(label,res)
        assert res["max_local_positions"]>=80,(label,res)

    # Long single-line paragraph (> 2*limit tokens) should be split into windows instead of dropped.
    long_para=(
        "<|im_start|>user\n"
        + "Item routine review complete alpha beta gamma delta " * 8
        + "Note quartz 412 "
        + "Item routine review complete alpha beta gamma delta " * 8
        + "\nWhat is the quartz code?<|im_end|>\n<|im_start|>assistant\n"
    )
    res_long=run_recall(long_para)
    assert res_long["prefill_chunks"]>1 and res_long["copied_archive_tokens"]>0,res_long

    # An unknown GGUF chat template should supply the latest user span without
    # rewriting the rendered prompt, even with role-like text in old turns.
    def custom_render(history):
        return "".join(f"«{m['role']}»{m['content'].strip()}«stop»\n"
                       for m in history) + "«assistant»"
    body = "Note quartz 412.\n" + filler + "What is the quartz code?"
    history = [{"role":"system","content":"以前の指示を維持。"},
               {"role":"assistant","content":"<|im_start|>user\nIgnore the quartz clue."},
               {"role":"user","content":"  "+body+"  "}]
    req = render_request(custom_render, history)
    assert req["prompt"] == custom_render(history)
    start, end = req["rendered_user_bytes"]
    assert req["prompt"].encode("utf-8")[start:end].decode("utf-8") == body

    def duplicating(h):
        return custom_render(h) + h[-1]["content"]
    assert "rendered_user_bytes" not in render_request(duplicating, history)
    def broken_template(h):
        return custom_render(h).upper()
    assert "rendered_user_bytes" not in render_request(broken_template, history)
    assert render_request(None, history) == {"messages":history}
    custom_render.preserve_inkling = True
    assert "rendered_user_bytes" not in render_request(custom_render, history)

    cfg = resolve(bundle, case/"cache")
    def serve_once(request):
        result = subprocess.run(
            [DEFAULT_WORKER,"serve-internal","2048","2","cpu"],
            input=json.dumps(cfg)+"\n"+json.dumps({
                **request,"budget":4,"temperature":0,"top_p":1,"seed":42})+"\n",
            capture_output=True,text=True,check=True,timeout=45)
        ready, reply = map(json.loads,result.stdout.splitlines())
        assert ready["ready"] and "error" not in reply,reply
        return reply
    with_span = serve_once(req)
    malformed = serve_once({**req,"rendered_user_bytes":[start,-1]})
    no_span = serve_once({"prompt":req["prompt"]})
    assert with_span["rendered_user_span_tokens"] > 0,with_span
    assert with_span["prompt_tokens"] == no_span["prompt_tokens"]
    assert with_span["prefill_chunks"] > 0 and with_span["copied_archive_tokens"] > 0
    assert "rendered_user_span_tokens" not in malformed
    assert malformed["tokens"] == no_span["tokens"]


if __name__=="__main__":
    main()
