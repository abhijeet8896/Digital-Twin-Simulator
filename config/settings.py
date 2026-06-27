"""
Configuration management module for Digital Twin Business Analytics System.

Handles loading, validation, and access to all system configuration parameters
from YAML files with environment variable override support.
"""

import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


logger = logging.getLogger(__name__)


class ConfigManager:
    """
    Centralized configuration manager for the Digital Twin system.

    Loads configuration from YAML files and provides typed access to all
    configuration sections including data, models, simulation, and dashboard settings.
    """

    _instance: Optional["ConfigManager"] = None
    _config: Dict[str, Any] = {}

    def __new__(cls, config_path: Optional[str] = None) -> "ConfigManager":
        """Implement singleton pattern for configuration manager."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, config_path: Optional[str] = None) -> None:
        """
        Initialize the configuration manager.

        Args:
            config_path: Path to the YAML configuration file. Defaults to
                         'config/config.yaml' relative to project root.
        """
        if self._initialized:
            return

        self._project_root = Path(__file__).parent.parent
        self._config_path = config_path or str(self._project_root / "config" / "config.yaml")
        self._config = self._load_config()
        self._initialized = True
        logger.info(f"Configuration loaded from {self._config_path}")

    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file.

        Returns:
            Dictionary containing all configuration parameters.

        Raises:
            FileNotFoundError: If the configuration file does not exist.
            yaml.YAMLError: If the YAML file is malformed.
        """
        config_file = Path(self._config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {self._config_path}")

        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        config = self._apply_env_overrides(config)
        self._ensure_directories(config)
        return config

    def _apply_env_overrides(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply environment variable overrides to configuration.

        Args:
            config: Base configuration dictionary.

        Returns:
            Configuration with environment variable overrides applied.
        """
        env_mappings = {
            "DT_LOG_LEVEL": ("logging", "level"),
            "DT_DATA_SAMPLES": ("data", "synthetic_samples"),
            "DT_RANDOM_SEED": ("data", "random_seed"),
            "DT_MC_ITERATIONS": ("simulation", "monte_carlo_iterations"),
        }

        for env_var, (section, key) in env_mappings.items():
            value = os.environ.get(env_var)
            if value is not None:
                if section in config and key in config[section]:
                    original_type = type(config[section][key])
                    try:
                        config[section][key] = original_type(value)
                        logger.debug(f"Override applied: {section}.{key} = {value}")
                    except (ValueError, TypeError) as e:
                        logger.warning(f"Failed to apply env override {env_var}: {e}")

        return config

    def _ensure_directories(self, config: Dict[str, Any]) -> None:
        """
        Create required directories if they do not exist.

        Args:
            config: Configuration dictionary containing directory paths.
        """
        directories = [
            self._project_root / "data" / "raw",
            self._project_root / "data" / "processed",
            self._project_root / "outputs" / "models",
            self._project_root / "outputs" / "logs",
            self._project_root / "outputs" / "reports",
            self._project_root / "outputs" / "charts",
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    def get(self, *keys: str, default: Any = None) -> Any:
        """
        Get a configuration value using dot-notation keys.

        Args:
            *keys: Sequence of keys to traverse the configuration hierarchy.
            default: Default value if the key path does not exist.

        Returns:
            Configuration value at the specified key path.

        Example:
            >>> config.get('models', 'xgboost_params', 'n_estimators')
            200
        """
        current = self._config
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current

    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get an entire configuration section.

        Args:
            section: Top-level configuration section name.

        Returns:
            Dictionary containing all parameters for the section.
        """
        return self._config.get(section, {})

    @property
    def project_root(self) -> Path:
        """Return the project root directory path."""
        return self._project_root

    @property
    def data_config(self) -> Dict[str, Any]:
        """Return data configuration section."""
        return self.get_section("data")

    @property
    def model_config(self) -> Dict[str, Any]:
        """Return models configuration section."""
        return self.get_section("models")

    @property
    def simulation_config(self) -> Dict[str, Any]:
        """Return simulation configuration section."""
        return self.get_section("simulation")

    @property
    def business_rules(self) -> Dict[str, Any]:
        """Return business rules configuration section."""
        return self.get_section("business_rules")

    @property
    def kpis(self) -> Dict[str, Any]:
        """Return KPI configuration section."""
        return self.get_section("kpis")

    @property
    def analytics_config(self) -> Dict[str, Any]:
        """Return analytics configuration section."""
        return self.get_section("analytics")

    @property
    def dashboard_config(self) -> Dict[str, Any]:
        """Return dashboard configuration section."""
        return self.get_section("dashboard")

    def reload(self) -> None:
        """Reload configuration from disk."""
        self._config = self._load_config()
        logger.info("Configuration reloaded")

    def to_dict(self) -> Dict[str, Any]:
        """Return the full configuration as a dictionary."""
        return self._config.copy()


def setup_logging(config: Optional[ConfigManager] = None) -> None:
    """
    Configure application-wide logging.

    Args:
        config: Configuration manager instance. If None, uses defaults.
    """
    if config is None:
        log_level = "INFO"
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        log_file = "outputs/logs/digital_twin.log"
    else:
        log_level = config.get("logging", "level", default="INFO")
        log_format = config.get(
            "logging", "format",
            default="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        log_file = config.get("logging", "file", default="outputs/logs/digital_twin.log")

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=log_format,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="a", encoding="utf-8"),
        ],
    )

    logging.getLogger("prophet").setLevel(logging.WARNING)
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("numba").setLevel(logging.WARNING)


def get_config() -> ConfigManager:
    """
    Get or create the singleton configuration manager instance.

    Returns:
        ConfigManager singleton instance.
    """
    return ConfigManager()
