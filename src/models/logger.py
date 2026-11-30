
import logging
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Create logs directory
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Log file path
LOG_FILE = LOG_DIR / "application.log"

# Configure logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True
)

# Create logger
logger = logging.getLogger("RetailCustomerIntelligence")

# Test logging
logger.info("Application logging system initialized.")

print("Logging system configured successfully!")
print("Log File:", LOG_FILE)
