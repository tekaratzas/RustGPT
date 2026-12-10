//! Binary entry point for the RustGPT application; the application module owns
//! argument parsing and the end-to-end train, load, chat, and API workflows.

/// Starts the application and returns any startup or runtime error to the process.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    llm::app::run()
}
