//! Repository tasks. Run with `bazelisk run //crates/xtask -- <task>`.
//!
//! `update-llama [--check]` refreshes the source lists, version headers, flags and Rust bindings
//! in `third_party/llama_cpp/generated` from the archive that `MODULE.bazel` pins. Run it on a Mac.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, exit};

use serde_json::Value;

const GENERATED: &str = "third_party/llama_cpp/generated";
const FLAGS: &str = "cmake_flags.txt";
const TARGETS: [&str; 5] = ["ggml-base", "ggml-cpu", "ggml-metal", "ggml", "llama"];

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["update-llama"] => update_llama(false),
        ["update-llama", "--check"] => update_llama(true),
        _ => {
            eprintln!("usage: bazelisk run //crates/xtask -- update-llama [--check]");
            exit(2);
        }
    }
}

fn update_llama(check: bool) {
    let root = PathBuf::from(env::var("BUILD_WORKSPACE_DIRECTORY").expect("run this with bazelisk run"));
    let module = fs::read_to_string(root.join("MODULE.bazel")).unwrap();
    let commit = single_line_value(&module, "LLAMA_COMMIT = \"", "\"");
    assert!(
        commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit()),
        "LLAMA_COMMIT is not a commit hash: {commit}"
    );
    let mapping: Value = serde_json::from_str(&bazel(&root, &["mod", "dump_repo_mapping", ""])).unwrap();
    let repo = mapping["llama_cpp"].as_str().unwrap();
    bazel(&root, &["fetch", &format!("--repo=@@{repo}")]);
    let source = PathBuf::from(bazel(&root, &["info", "output_base"]).trim()).join("external").join(repo);

    let directory = tempfile::tempdir().unwrap();
    let arm = directory.path().join("arm64");
    let x86 = directory.path().join("x86_64");
    let targets = configure(&source, &arm, commit);
    let x86_cpu = configure(&source, &x86, commit).remove("ggml-cpu").unwrap();
    let mut flag_targets: Vec<(&str, &Value)> = TARGETS.iter().map(|&name| (name, &targets[name])).collect();
    flag_targets.push(("ggml-cpu x86_64", &x86_cpu));
    let outputs = [
        ("sources.bzl", manifest(&targets, &x86_cpu, &source)),
        (FLAGS, compile_flags(&flag_targets)),
        ("llama-version.h", fs::read_to_string(arm.join("src/llama-version.h")).unwrap()),
        ("ggml-version.h", fs::read_to_string(arm.join("ggml/src/ggml-version.h")).unwrap()),
        ("bindings.rs", bindings(&source, &module)),
    ];

    let generated = root.join(GENERATED);
    let recorded = fs::read_to_string(generated.join(FLAGS)).ok();
    let flags_changed = recorded.as_deref() != Some(outputs[1].1.as_str());
    for (name, content) in &outputs {
        let path = generated.join(name);
        if check {
            if fs::read_to_string(&path).ok().as_deref() != Some(content.as_str()) {
                fail(&format!("Stale {name}. Run update-llama without --check."));
            }
        } else {
            fs::write(&path, content).unwrap();
        }
    }
    if flags_changed {
        fail(&format!(
            "Upstream compile settings changed. Compare the {FLAGS} diff with llama_cpp.BUILD.bazel."
        ));
    }
}

/// Returns the text between `start` and `end` on the one line that consists of exactly that.
fn single_line_value<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
    let values: Vec<&str> =
        text.lines().filter_map(|line| line.strip_prefix(start)?.strip_suffix(end)).collect();
    assert_eq!(values.len(), 1, "expected one line like {start}…{end}");
    values[0]
}

fn bazel(root: &Path, args: &[&str]) -> String {
    let output = Command::new("bazelisk")
        .args(args)
        .current_dir(root)
        .stderr(std::process::Stdio::inherit())
        .output()
        .unwrap();
    assert!(output.status.success(), "bazelisk {args:?} failed");
    String::from_utf8(output.stdout).unwrap()
}

/// Returns upstream's CMake targets, configured for the CPU that `build` is named after.
fn configure(source: &Path, build: &Path, commit: &str) -> BTreeMap<String, Value> {
    let api = build.join(".cmake/api/v1");
    fs::create_dir_all(api.join("query")).unwrap();
    fs::write(api.join("query/codemodel-v2"), "").unwrap();
    let architecture = build.file_name().unwrap().to_str().unwrap();
    let options = [
        ("CMAKE_OSX_ARCHITECTURES", architecture),
        // The archive has no Git metadata. Keep GGML from overriding the pinned commit.
        ("GIT_EXE", "OFF"),
        ("GIT_EXECUTABLE", "OFF"),
        ("CMAKE_DISABLE_FIND_PACKAGE_Git", "ON"),
        ("LLAMA_BUILD_COMMIT", commit),
        ("LLAMA_BUILD_IS_DEV", "OFF"),
        ("BUILD_SHARED_LIBS", "OFF"),
        ("LLAMA_BUILD_COMMON", "OFF"),
        ("LLAMA_BUILD_APP", "OFF"),
        ("GGML_NATIVE", "OFF"),
        ("GGML_OPENMP", "OFF"),
        ("GGML_BLAS", "OFF"),
        ("GGML_METAL", "ON"),
        ("GGML_METAL_EMBED_LIBRARY", "ON"),
        ("GGML_CUDA", "OFF"),
        ("GGML_CCACHE", "OFF"),
    ];
    let status = Command::new("cmake")
        .args(["-G", "Ninja", "-S"])
        .arg(source)
        .arg("-B")
        .arg(build)
        .args(options.iter().map(|(name, value)| format!("-D{name}={value}")))
        // GGML turns off its default x86 features when this is set, as it is in a Nix shell.
        .env_remove("SOURCE_DATE_EPOCH")
        .status()
        .unwrap();
    assert!(status.success(), "cmake failed for {architecture}");

    let reply = api.join("reply");
    let indexes: Vec<PathBuf> = fs::read_dir(&reply)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let name = path.file_name().unwrap().to_str().unwrap();
            name.starts_with("index-") && name.ends_with(".json")
        })
        .collect();
    assert_eq!(indexes.len(), 1, "expected one CMake reply index");
    let index = read_json(&indexes[0]);
    let model = read_json(&reply.join(index["reply"]["codemodel-v2"]["jsonFile"].as_str().unwrap()));
    let configurations = model["configurations"].as_array().unwrap();
    assert_eq!(configurations.len(), 1, "expected one CMake configuration");
    let files: BTreeMap<&str, &str> = configurations[0]["targets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| (t["name"].as_str().unwrap(), t["jsonFile"].as_str().unwrap()))
        .collect();
    TARGETS.iter().map(|&name| (name.to_string(), read_json(&reply.join(files[name])))).collect()
}

fn manifest(targets: &BTreeMap<String, Value>, x86_cpu: &Value, source: &Path) -> String {
    let mut lists: BTreeMap<String, BTreeSet<String>> =
        targets.iter().map(|(name, target)| (name.clone(), source_paths(target))).collect();
    // Bazel compiles the model glob directly, without CMake's unity files.
    let models: BTreeSet<String> = fs::read_dir(source.join("src/models"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "cpp"))
        .map(|path| path.strip_prefix(source).unwrap().to_str().unwrap().to_string())
        .collect();
    assert!(!models.is_empty() && models.is_subset(&lists["llama"]), "Check the upstream model glob");
    let llama = &lists["llama"] - &models;
    lists.insert("llama".into(), llama.into_iter().filter(|p| !p.contains("/Unity/unity_")).collect());

    let arm = lists.remove("ggml-cpu").unwrap();
    let x86 = source_paths(x86_cpu);
    assert!(!arm.is_subset(&x86) && !x86.is_subset(&arm), "The CPU source lists don't differ");
    lists.insert("ggml-cpu".into(), &arm & &x86);
    lists.insert("ggml-cpu-arm".into(), &arm - &x86);
    lists.insert("ggml-cpu-x86".into(), &x86 - &arm);

    let mut lines = vec![r#""""Sources generated by crates/xtask.""""#.to_string()];
    for (name, paths) in &lists {
        assert!(
            !paths.is_empty()
                && paths.iter().all(|p| {
                    [".c", ".cpp", ".m"].iter().any(|e| p.ends_with(e)) && !Path::new(p).is_absolute()
                }),
            "{paths:?}"
        );
        lines.push(String::new());
        lines.push(format!("{}_SRCS = [", name.to_uppercase().replace('-', "_")));
        lines.extend(paths.iter().map(|p| format!("    \"{p}\",")));
        lines.push("]".into());
    }
    lines.join("\n") + "\n"
}

fn source_paths(target: &Value) -> BTreeSet<String> {
    target["sources"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| !s["isGenerated"].as_bool().unwrap_or(false))
        .map(|s| s["path"].as_str().unwrap().to_string())
        .filter(|p| !p.ends_with(".h"))
        .collect()
}

/// Lists settings that Bazel must match by hand. Warnings and host settings are left out.
fn compile_flags(targets: &[(&str, &Value)]) -> String {
    let mut lines =
        vec!["# Mac compile settings generated by crates/xtask. Bazel does not read this.".to_string()];
    for (name, target) in targets {
        let mut groups: Vec<&Value> = target["compileGroups"].as_array().unwrap().iter().collect();
        groups.sort_by_key(|g| g["language"].as_str().unwrap());
        for group in groups {
            let mut flags: BTreeSet<String> = group["defines"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|d| format!("-D{}", d["define"].as_str().unwrap()))
                .collect();
            for fragment in group["compileCommandFragments"].as_array().into_iter().flatten() {
                let words = shlex::split(fragment["fragment"].as_str().unwrap()).unwrap();
                let mut words = words.into_iter();
                while let Some(word) = words.next() {
                    if word == "-isysroot" || word == "-arch" {
                        words.next().unwrap();
                    } else if !word.starts_with("-W") && !word.starts_with("-mmacosx-version-min") {
                        flags.insert(word);
                    }
                }
            }
            lines.push(String::new());
            lines.push(format!("{name} {}", group["language"].as_str().unwrap()));
            lines.extend(flags.iter().map(|flag| format!("  {flag}")));
        }
    }
    lines.join("\n") + "\n"
}

/// Generates Rust declarations for llama.h, the same on every supported platform.
fn bindings(source: &Path, module: &str) -> String {
    let rust = single_line_value(module, "    versions = [\"", "\"],");
    let output = Command::new("bindgen")
        .arg(source.join("include/llama.h"))
        .args([
            &format!("--rust-target={rust}"),
            "--disable-header-comment",
            "--allowlist-function=llama_.*",
            "--allowlist-type=llama_.*",
            "--allowlist-var=LLAMA_.*",
            // These take a FILE*, which would bring in the C library's own FILE layout.
            "--blocklist-function=.*_file_ptr",
            "--blocklist-type=FILE|_IO_.*|__.*",
            "--",
        ])
        .arg(format!("-I{}", source.join("ggml/include").display()))
        .stderr(std::process::Stdio::inherit())
        .output()
        .unwrap();
    assert!(output.status.success(), "bindgen failed");
    "// Generated by crates/xtask from include/llama.h.\n\
     #![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]\n\n"
        .to_string()
        + &String::from_utf8(output.stdout).unwrap()
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    exit(1);
}
