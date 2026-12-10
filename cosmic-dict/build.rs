use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let vendor_src = match env::var_os("PARAKEET_REDUX_C_SRC") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => manifest_dir.join("vendor/parakeet-redux-c/src"),
    };

    println!("cargo:rerun-if-env-changed=PARAKEET_REDUX_C_SRC");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", vendor_src.display());

    let pk_header = vendor_src.join("pk.h");
    assert!(
        pk_header.is_file(),
        "parakeet-redux-c sources not found at {} (missing pk.h)",
        vendor_src.display()
    );

    let mut c_files = Vec::new();
    for entry in std::fs::read_dir(&vendor_src).expect("failed to read parakeet-redux-c/src") {
        let path = entry.expect("invalid directory entry").path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let ext = path.extension().and_then(|s| s.to_str());
        if matches!(ext, Some("c" | "h")) {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        if ext == Some("c") && name != "main.c" {
            c_files.push(path);
        }
    }
    c_files.sort();
    assert!(
        !c_files.is_empty(),
        "no C translation units found in {}",
        vendor_src.display()
    );

    let mut build = cc::Build::new();
    build
        .include(&vendor_src)
        .opt_level(3)
        .flag_if_supported("-std=c11")
        .flag_if_supported("-fno-math-errno")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-unused-function")
        .define("_DEFAULT_SOURCE", None);

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_arch == "x86_64" {
        build
            .flag_if_supported("-mavx2")
            .flag_if_supported("-mfma")
            .flag_if_supported("-mf16c");
    } else if target_arch == "aarch64" {
        build.flag_if_supported("-march=armv8.2-a+dotprod+fp16");
    }

    for path in &c_files {
        build.file(path);
    }

    build.compile("parakeet_redux_c");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=pthread");
}
