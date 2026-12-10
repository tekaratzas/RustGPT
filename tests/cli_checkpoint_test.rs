use std::{
    fs,
    io::Write,
    process::{Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn pretraining_saves_by_data_folder_and_refuses_to_overwrite() {
    let temp_dir = std::env::temp_dir().join(format!(
        "rustgpt-cli-checkpoint-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let training_dir = temp_dir.join("data_1");
    fs::create_dir_all(&training_dir).unwrap();
    fs::write(training_dir.join("pretraining_data.json"), "[]").unwrap();
    fs::write(training_dir.join("chat_training_data.json"), "[]").unwrap();

    let run_training = || {
        Command::new(env!("CARGO_BIN_EXE_llm"))
            .current_dir(&temp_dir)
            .args(["--pre-train", "data_1/"])
            .stdin(Stdio::null())
            .output()
            .unwrap()
    };

    let first = run_training();
    assert!(
        first.status.success(),
        "training failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let model_dir = temp_dir.join("models/model_data_1");
    let manifest = fs::read(model_dir.join("manifest.json")).unwrap();
    assert!(model_dir.join("transformers.json").is_file());

    let second = run_training();
    assert!(!second.status.success());
    assert!(String::from_utf8_lossy(&second.stderr).contains("Model destination already exists"));
    assert_eq!(fs::read(model_dir.join("manifest.json")).unwrap(), manifest);

    let data_1 = temp_dir.join("data/training-data/data_1");
    let data_2 = temp_dir.join("data/training-data/data_2");
    fs::create_dir_all(&data_1).unwrap();
    fs::create_dir_all(&data_2).unwrap();
    fs::write(
        data_1.join("chat_training_data.json"),
        r#"["User: hello Assistant: first dataset </s>"]"#,
    )
    .unwrap();
    fs::write(
        data_2.join("chat_training_data.json"),
        r#"["User: hello Assistant: second dataset </s>"]"#,
    )
    .unwrap();
    let examples = model_dir.join("chat_training_data.json");
    fs::write(
        &examples,
        r#"["User: hello Assistant: saved snapshot </s>"]"#,
    )
    .unwrap();
    let run_chat = || {
        let mut child = Command::new(env!("CARGO_BIN_EXE_llm"))
            .current_dir(&temp_dir)
            .args(["--load", "models/model_data_1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(b"hello\nexit\n")
            .unwrap();
        child.wait_with_output().unwrap()
    };
    let snapshot = run_chat();
    assert!(snapshot.status.success());
    assert!(String::from_utf8_lossy(&snapshot.stdout).contains("Model output: saved snapshot"));

    fs::remove_file(examples).unwrap();
    let legacy = run_chat();
    assert!(legacy.status.success());
    assert!(String::from_utf8_lossy(&legacy.stdout).contains("Model output: first dataset"));
    assert!(String::from_utf8_lossy(&legacy.stderr).contains("assuming matching dataset"));
    fs::remove_dir_all(temp_dir).unwrap();
}
