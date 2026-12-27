use std::{env, path::PathBuf, process::Command};

fn env_flag_on(name: &str) -> bool {
    env::var(name)
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"))
        .unwrap_or(false)
}

fn main() {
    println!("cargo:rerun-if-env-changed=MOONCAKE_TE_LIB_PATH");
    println!("cargo:rerun-if-env-changed=MOONCAKE_AUTO_BUILD");
    println!("cargo:rerun-if-changed=scripts/build_mooncake.sh");

    if env::var_os("CARGO_FEATURE_MOONCAKE").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let lib_path = env::var("MOONCAKE_TE_LIB_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            manifest_dir
                .join(".deps/mooncake/build/mooncake-transfer-engine/src/libtransfer_engine.so")
        });

    if lib_path.is_file() {
        return;
    }

    if env_flag_on("MOONCAKE_AUTO_BUILD") {
        let script = manifest_dir.join("scripts/build_mooncake.sh");
        let status = Command::new(&script)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", script.display()));
        assert!(
            status.success(),
            "{} exited with status {status}",
            script.display()
        );
        assert!(
            lib_path.is_file(),
            "Mooncake build finished but {} was not found",
            lib_path.display()
        );
    } else {
        println!(
            "cargo:warning=Mooncake feature enabled, but {} was not found. \
             Run ./rust/engine/scripts/build_mooncake.sh, set MOONCAKE_TE_LIB_PATH, \
             or build with MOONCAKE_AUTO_BUILD=1.",
            lib_path.display()
        );
    }
}
