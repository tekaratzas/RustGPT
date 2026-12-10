use std::{error::Error, fmt, fs};

use csv::ReaderBuilder;

/// Holds separate text collections for general language pretraining and chats.
pub struct Dataset {
    /// General text for next-token language modeling and broad language patterns.
    pub pretraining_data: Vec<String>,
    /// Prompt/response examples used later to tune instruction-following behavior.
    pub chat_training_data: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
#[allow(clippy::upper_case_acronyms)]
/// File format used to read both dataset paths.
pub enum DatasetType {
    /// JSON array containing text strings.
    JSON,
    /// CSV records, joined into one text string per record.
    CSV,
}

#[derive(Debug)]
/// Errors that can occur while reading or parsing dataset files.
pub enum DatasetError {
    /// The file could not be opened or read.
    Io(std::io::Error),
    /// The JSON file did not contain the expected string array.
    Json(serde_json::Error),
    /// A CSV record could not be read.
    Csv(csv::Error),
}

impl fmt::Display for DatasetError {
    /// Writes a readable description of the underlying I/O or parse error.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Json(error) => write!(formatter, "JSON error: {error}"),
            Self::Csv(error) => write!(formatter, "CSV error: {error}"),
        }
    }
}

/// Exposes dataset-loading errors through Rust's standard error interface.
impl Error for DatasetError {}

/// Converts file-system errors into dataset-loading errors.
impl From<std::io::Error> for DatasetError {
    /// Preserves the original I/O error and its details.
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// Converts JSON parsing errors into dataset-loading errors.
impl From<serde_json::Error> for DatasetError {
    /// Preserves the original JSON parser error.
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

/// Converts CSV parsing errors into dataset-loading errors.
impl From<csv::Error> for DatasetError {
    /// Preserves the original CSV parser error.
    fn from(error: csv::Error) -> Self {
        Self::Csv(error)
    }
}

impl Dataset {
    /// Loads pretraining and chat-training texts from two files of the same format.
    /// Returns `Vec<String>` collections: one string per JSON element or CSV record.
    /// Pretraining teaches general next-token patterns; chat examples can later
    /// tune the model to follow instructions.
    pub fn new(
        pretraining_data_path: String,
        chat_training_data_path: String,
        type_of_data: DatasetType,
    ) -> Result<Self, DatasetError> {
        let pretraining_data = match type_of_data {
            DatasetType::CSV => get_data_from_csv(pretraining_data_path)?,
            DatasetType::JSON => get_data_from_json(pretraining_data_path)?,
        };

        let chat_training_data = match type_of_data {
            DatasetType::CSV => get_data_from_csv(chat_training_data_path)?,
            DatasetType::JSON => get_data_from_json(chat_training_data_path)?,
        };

        Ok(Self {
            pretraining_data,
            chat_training_data,
        })
    }
}

/// Reads a JSON file containing an array of strings into one vector.
fn get_data_from_json(path: String) -> Result<Vec<String>, DatasetError> {
    let data_json = fs::read_to_string(path)?;
    let data: Vec<String> = serde_json::from_str(&data_json)?;
    Ok(data)
}

/// Reads CSV records into strings, joining each record's fields with commas.
fn get_data_from_csv(path: String) -> Result<Vec<String>, DatasetError> {
    let file = fs::File::open(path)?;
    let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);
    let mut data = Vec::new();

    for result in rdr.records() {
        let record = result?;
        data.push(record.iter().collect::<Vec<_>>().join(","));
    }

    Ok(data)
}

#[allow(dead_code)]
/// Shuffles the input texts reproducibly using `seed` and partitions them into
/// training, validation, and test sets. Returns three `Vec<String>` values in
/// that order. Fractions are clamped to `[0, 0.5]`; test size is computed first,
/// then validation size from the remaining examples. Holding validation/test
/// examples out measures generalization during pretraining or instruction tuning.
pub fn split_texts(
    texts: &[String],
    validation_fraction: f32,
    test_fraction: f32,
    seed: u64,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    use rand::{SeedableRng, seq::SliceRandom};

    let mut shuffled = texts.to_vec();
    shuffled.shuffle(&mut rand::rngs::StdRng::seed_from_u64(seed));

    let validation_fraction = validation_fraction.clamp(0.0, 0.5);
    let test_fraction = test_fraction.clamp(0.0, 0.5);
    let test_size = ((texts.len() as f32 * test_fraction).floor() as usize).min(texts.len());
    let remaining = texts.len().saturating_sub(test_size);
    let validation_size =
        ((remaining as f32 * validation_fraction).floor() as usize).min(remaining);

    let test = shuffled
        .drain(texts.len().saturating_sub(test_size)..)
        .collect();
    let validation = shuffled
        .drain(shuffled.len().saturating_sub(validation_size)..)
        .collect();
    (shuffled, validation, test)
}
