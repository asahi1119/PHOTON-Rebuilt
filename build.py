"""Build the Shino Engine worker with a compatible llama.cpp checkout."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    layout=parser.add_mutually_exclusive_group()
    layout.add_argument("--llama-source",type=Path,help="llama.cpp checkout directory")
    layout.add_argument("--engine",type=Path,help="ShinoEngine directory")
    parser.add_argument("--llama-lib",type=Path,help="Directory containing the llama.cpp shared libraries")
    parser.add_argument("--cuda-lib",type=Path,help="Optional CUDA library directory")
    parser.add_argument("--vulkan",action="store_true",
                        help="Windows: also build llama.cpp's Vulkan backend for --device gpu")
    native_name="photon-core.exe" if os.name=="nt" else "photon-core"
    parser.add_argument("--output",type=Path,default=ROOT/".build"/native_name)
    args=parser.parse_args()
    if args.vulkan and os.name!="nt":
        parser.error("--vulkan applies to the Windows CMake build")
    if args.llama_source is not None:
        headers=args.llama_source.resolve()
        library=args.llama_lib or headers/"build/bin"
        cuda=args.cuda_lib
    else:
        engine=(args.engine or Path.home()/"ShinoEngine").resolve()
        headers=engine/"src/llama.cpp"
        library=args.llama_lib or engine/"bin-unlock-parallel"
        cuda=args.cuda_lib or engine/"cuda/lib"
    library=library.resolve()
    cuda=cuda.resolve() if cuda is not None else None
    binary=args.output.resolve()
    binary.parent.mkdir(parents=True,exist_ok=True)
    if os.name=="nt":
        if args.llama_lib is not None or args.cuda_lib is not None:
            parser.error("the Windows build uses the llama.cpp source via CMake")
        if binary.suffix.lower()!=".exe":
            parser.error("Windows output must be an .exe file")
        # The Vulkan build needs the Vulkan headers, loader and glslc, and
        # the program then needs the GPU driver's vulkan-1.dll to start.
        build_dir=ROOT/(".build/windows-vulkan" if args.vulkan else ".build/windows")
        generator=os.environ.get("CMAKE_GENERATOR", "")
        platform=["-A","x64"] if not generator or generator.startswith("Visual Studio ") else []
        vulkan=[]
        if args.vulkan and "VULKAN_SDK" not in os.environ and (glslc:=shutil.which("glslc")):
            # Without the LunarG SDK, use the toolchain prefix that provides
            # glslc, such as MSYS2 UCRT64 with its vulkan-devel and shaderc packages.
            vulkan=[f"-DCMAKE_PREFIX_PATH={Path(glslc).resolve().parent.parent}"]
        subprocess.run([
            "cmake","-S",str(ROOT),"-B",str(build_dir),*platform,
            "-DCMAKE_BUILD_TYPE=Release","-DBUILD_SHARED_LIBS=OFF","-DGGML_CUDA=OFF",
            f"-DGGML_VULKAN={'ON' if args.vulkan else 'OFF'}",*vulkan,
            f"-DSHINO_LLAMA_SOURCE={headers}",f"-DSHINO_WORKER_DIR={build_dir}",
            "-DSHINO_WORKER_NAME=photon-core",
        ],check=True)
        subprocess.run(["cmake","--build",str(build_dir),"--config","Release",
                        "--target","photon-core","--parallel"],check=True)
        # Keep the linker's output inside the build directory so Ninja can use a relative path.
        built_worker=build_dir/native_name
        if built_worker != binary:
            shutil.copy2(built_worker,binary)
        return
    if not (headers/"include/llama.h").is_file() or not (library/"libllama.so").is_file():
        parser.error("specify the matching llama.cpp checkout and shared build with --llama-source and --llama-lib")
    search_paths=[library]
    cuda_runtime=[]
    if cuda is not None and all((cuda/f"lib{name}.so").exists() for name in ("cudart","cublas","cublasLt")):
        search_paths.append(cuda)
        cuda_runtime=["-Wl,--no-as-needed","-L",str(cuda),"-lcudart","-lcublas","-lcublasLt","-Wl,--as-needed"]
    search_path=":".join(map(str,search_paths))
    subprocess.run(["g++","-std=c++17","-O2","-I",str(headers/"include"),
                    "-I",str(headers/"ggml/include"),"-I",str(headers/"vendor"),
                    str(ROOT/"src/convert_unlock.cpp"),"-L",str(library),
                    "-Wl,--disable-new-dtags",f"-Wl,-rpath,{search_path}",f"-Wl,-rpath-link,{search_path}",
                    "-lllama","-lggml","-lggml-base",*cuda_runtime,
                    "-o",str(binary)],check=True)


if __name__=="__main__":
    main()
