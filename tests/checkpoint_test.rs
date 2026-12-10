use std::path::{Path, PathBuf};

use llm::{
    LLM,
    checkpoint::{
        ensure_model_path_available, load_checkpoint_chat_examples, model_path_for_training,
        save_new_checkpoint,
    },
    startup_ui::SaveFormat,
};

#[test]
fn model_path_uses_training_folder_name() {
    assert_eq!(
        model_path_for_training(Path::new("data/training-data/data_1/")).unwrap(),
        PathBuf::from("models/model_data_1")
    );
    assert_eq!(
        model_path_for_training(Path::new("/tmp/custom-dataset")).unwrap(),
        PathBuf::from("models/model_custom-dataset")
    );
    assert_eq!(
        model_path_for_training(Path::new("data/training-data/data_2/.")).unwrap(),
        PathBuf::from("models/model_data_2")
    );
}

#[test]
fn saving_new_checkpoint_does_not_overwrite_existing_directory() {
    let base = std::env::temp_dir().join(format!(
        "rustgpt-model-save-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let path = base.join("model_example.json");
    let llm = LLM::default();
    let chat_data = vec!["User: hello Assistant: hi </s>".to_string()];
    save_new_checkpoint(&llm, &path, &chat_data, SaveFormat::Json).unwrap();
    assert!(path.join("manifest.json").is_file());
    assert_eq!(load_checkpoint_chat_examples(&path).unwrap(), chat_data);
    let manifest = std::fs::read(path.join("manifest.json")).unwrap();
    assert_eq!(
        ensure_model_path_available(&path).unwrap_err().kind(),
        std::io::ErrorKind::AlreadyExists
    );
    assert_eq!(
        save_new_checkpoint(&llm, &path, &[], SaveFormat::Json)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::AlreadyExists
    );
    assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(), manifest);
    std::fs::remove_dir_all(base).unwrap();
}
