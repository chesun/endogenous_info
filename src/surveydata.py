# module for importing survey data
import os
from dataclasses import dataclass
import pandas as pd


__all__ = ["FilePaths", "SurveyData"]


@dataclass(frozen=True)
class FilePaths:
    """Class for holding file paths"""
    datapath: str = ("/Users/christinasun/Library/CloudStorage/"
                     "Dropbox/github_repos/endogenous_info/data")


treat_map: dict = {
    "b": 0,
    "v": 1,
    "em": 2,
    "e20": 3,
    "d": 4,
    "c": 5,
    "m": 6
}


@dataclass
class SurveyData:
    """ Class to hold survey dataset """
    filename: str
    datapath: str

    def __post_init__(self):
        self.data: pd.DataFrame = pd.read_csv(
            os.path.join(self.datapath, self.filename + ".csv"))

    def full_data(self) -> pd.DataFrame:
        """Create full dataset with all treatments"""
        return self.data

    def purpose(self) -> pd.DataFrame:
        """ Extract data on study purpose """
        purpose_data = self.data[[
            "responseid", "treat_asian", "order_dfe", "purpose"]]
        return purpose_data
