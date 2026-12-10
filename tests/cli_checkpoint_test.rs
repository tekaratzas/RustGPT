use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

struct ServerProcess(Child);

impl Drop for ServerProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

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

#[test]
fn binary_pretraining_saves_and_loads_without_json_files() {
    let temp_dir = std::env::temp_dir().join(format!(
        "rustgpt-cli-bin-{}-{}",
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

    let output = Command::new(env!("CARGO_BIN_EXE_llm"))
        .current_dir(&temp_dir)
        .args(["--pre-train", "data_1", "--save-format", "bin"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let model_dir = temp_dir.join("models/model_data_1");
    let entries: Vec<_> = fs::read_dir(&model_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(entries, vec!["model.bin"]);

    for checkpoint in ["models/model_data_1", "models/model_data_1/model.bin"] {
        let output = Command::new(env!("CARGO_BIN_EXE_llm"))
            .current_dir(&temp_dir)
            .args(["--load", checkpoint])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("Loaded model from"));
        assert!(!String::from_utf8_lossy(&output.stderr).contains("no chat examples"));
    }

    let output = Command::new(env!("CARGO_BIN_EXE_llm"))
        .current_dir(&temp_dir)
        .args(["--pre-train", "data_1", "--save-format", "json"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Model destination already exists"));
    fs::remove_dir_all(temp_dir).unwrap();
}

#[test]
fn binary_checkpoint_restores_saved_chat_examples() {
    let temp_dir = std::env::temp_dir().join(format!(
        "rustgpt-cli-bin-chat-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let model_dir = temp_dir.join("models/model_data_1");
    fs::create_dir_all(&model_dir).unwrap();
    llm::LLM::default()
        .save_binary_checkpoint(
            &model_dir.join("model.bin"),
            &["User: hello Assistant: saved binary answer </s>".to_string()],
        )
        .unwrap();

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
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("Model output: saved binary answer"));

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let child = Command::new(env!("CARGO_BIN_EXE_llm"))
        .current_dir(&temp_dir)
        .args([
            "--serve-api",
            &port.to_string(),
            "--load",
            "models/model_data_1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut server = ServerProcess(child);
    let mut output = BufReader::new(server.0.stdout.take().unwrap());
    let mut token = None;
    for line in output.by_ref().lines() {
        let line = line.unwrap();
        if let Some(key) = line.strip_prefix("API key (JWT, expires in 24 hours): ") {
            token = Some(key.to_string());
            break;
        }
    }
    let token = token.expect("server did not print an API key");
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let body = r#"{"prompt":"hello"}"#;
    write!(
        stream,
        "POST /generate HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let (headers, body) = response.split_once("\r\n\r\n").unwrap();
    assert!(headers.starts_with("HTTP/1.1 200"));
    let result: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(result["response"], "saved binary answer");
    drop(server);
    fs::remove_dir_all(temp_dir).unwrap();
}
