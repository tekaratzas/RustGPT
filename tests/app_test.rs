use std::io::Cursor;

use llm::{
    LLM,
    app::{RunMode, parse_args, run_interactive_chat},
    startup_ui::SaveFormat,
};

#[test]
fn interactive_chat_continues_until_exit() {
    let mut llm = LLM::default();
    let chat_data = vec!["User: hello Assistant: hi".to_string()];
    let mut input = Cursor::new("hello\nexit\n");
    let mut output = Vec::new();

    run_interactive_chat(&mut llm, &chat_data, &mut input, &mut output).unwrap();

    let output = String::from_utf8(output).unwrap();
    assert!(output.contains("Model output: hi"));
    assert!(output.contains("Exiting interactive mode."));
}

#[test]
fn parses_pretraining_command_with_data_path() {
    let args = vec!["--pre-train".to_string(), "data/set_1".to_string()];

    assert!(matches!(
        parse_args(&args),
        Ok(RunMode::PreTrain { path, format: SaveFormat::Json }) if path == std::path::Path::new("data/set_1")
    ));
}

#[test]
fn parses_and_validates_pretraining_save_format() {
    let args = ["--pre-train", "data/set_1", "--save-format", "bin"].map(String::from);
    assert!(matches!(
        parse_args(&args),
        Ok(RunMode::PreTrain {
            format: SaveFormat::Bin,
            ..
        })
    ));
    let args = ["--pre-train", "data/set_1", "--save-format", "json"].map(String::from);
    assert!(matches!(
        parse_args(&args),
        Ok(RunMode::PreTrain {
            format: SaveFormat::Json,
            ..
        })
    ));
    for args in [
        vec!["--pre-train", "data/set_1", "--save-format", "xml"],
        vec!["--pre-train", "data/set_1", "--save-format"],
        vec!["--load", "model", "--save-format", "bin"],
    ] {
        assert!(parse_args(&args.into_iter().map(String::from).collect::<Vec<_>>()).is_err());
    }
}

#[test]
fn parses_api_command_with_required_checkpoint() {
    let args = vec![
        "--serve-api".to_string(),
        "8080".to_string(),
        "--load".to_string(),
        "models/model_1".to_string(),
    ];

    assert!(matches!(
        parse_args(&args),
        Ok(RunMode::ServeApi { port: 8080, checkpoint })
            if checkpoint == std::path::Path::new("models/model_1")
    ));
}

#[test]
fn rejects_api_command_without_checkpoint() {
    let args = vec!["--serve-api".to_string(), "8080".to_string()];

    assert!(parse_args(&args).is_err());
}
