import json
import os
import logging
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PortfolioLoader:
    """
    Loads portfolio data from a JSON file.
    """

    def __init__(self, data_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "portfolio.json")):
        self.data_path = data_path
        self.portfolio_items: List[Dict[str, Any]] = []

    def load_portfolio(self) -> List[Dict[str, Any]]:
        """
        Load portfolio JSON.
        """
        try:
            with open(self.data_path, "r", encoding="utf-8") as f:
                self.portfolio_items = json.load(f)

            logger.info(
                f"Loaded {len(self.portfolio_items)} portfolio items."
            )

            return self.portfolio_items

        except FileNotFoundError:
            logger.error(f"Portfolio file not found: {self.data_path}")
            raise

        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON: {e}")
            raise

    def get_portfolio_texts(self) -> List[str]:
        """
        Convert portfolio items into text for embeddings.
        """

        texts = []

        for item in self.portfolio_items:
            text = f"""
Project: {item.get("project","")}
Role: {item.get("role","")}
Tech Stack: {", ".join(item.get("tech_stack", []))}
Description: {item.get("description","")}
Outcome: {item.get("outcome","")}
"""
            texts.append(text.strip())

        return texts

    def get_metadata(self) -> List[Dict[str, Any]]:
        """
        Metadata used inside ChromaDB.
        """

        metadata = []

        for item in self.portfolio_items:
            metadata.append(
                {
                    "id": item.get("id"),
                    "project": item.get("project"),
                    "role": item.get("role"),
                    "tech_stack": item.get("tech_stack"),
                    "description": item.get("description"),
                    "outcome": item.get("outcome"),
                }
            )

        return metadata


if __name__ == "__main__":

    loader = PortfolioLoader()

    portfolio = loader.load_portfolio()

    print(f"Loaded {len(portfolio)} projects.\n")

    for project in portfolio:
        print(project)