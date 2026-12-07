use std::error::Error;
use std::fmt;
use std::fs;

use csv::ReaderBuilder;

pub struct Dataset {
    pub pretraining_data: Vec<String>,
    pub chat_training_data: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
#[allow(clippy::upper_case_acronyms)]
pub enum DatasetType {
    JSON,
    CSV,
}

#[derive(Debug)]
pub enum DatasetError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Csv(csv::Error),
}

impl fmt::Display for DatasetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Json(error) => write!(formatter, "JSON error: {error}"),
            Self::Csv(error) => write!(formatter, "CSV error: {error}"),
        }
    }
}

impl Error for DatasetError {}

impl From<std::io::Error> for DatasetError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<serde_json::Error> for DatasetError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

impl From<csv::Error> for DatasetError {
    fn from(error: csv::Error) -> Self {
        Self::Csv(error)
    }
}

impl Dataset {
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

fn get_data_from_json(path: String) -> Result<Vec<String>, DatasetError> {
    let data_json = fs::read_to_string(path)?;
    let data: Vec<String> = serde_json::from_str(&data_json)?;
    Ok(data)
}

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
pub fn split_texts(
    texts: &[String],
    validation_fraction: f32,
    test_fraction: f32,
    seed: u64,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    use rand::SeedableRng;
    use rand::seq::SliceRandom;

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
