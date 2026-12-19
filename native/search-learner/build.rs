use std::{env, path::PathBuf};
fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-changed=deterministic.cpp");
    let include =
        PathBuf::from(env::var_os("LIBTORCH").expect("set LIBTORCH to the libtorch directory"))
            .join("include");
    // The GPU kernels register through static initializers. The Linux
    // linker's default --as-needed can otherwise discard them.
    if include
        .parent()
        .unwrap()
        .join("lib/libtorch_cuda.so")
        .exists()
    {
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed,-ltorch_cuda,-lc10_cuda,--as-needed");
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(include)
        .file("deterministic.cpp")
        .compile("reproducible");
}
