import pandas as pd
from typing import Optional, List 

from kaggle.api.kaggle_api_extended import KaggleApi
from rdkit import Chem
from rdkit.Chem import Descriptors


class KaggleDatasetLoader:

    def __init__(self, dataset: str, filename: str, nrows: int = 1000):
        self.dataset = dataset
        self.filename = filename
        self.nrows = nrows
        self.df = None

    def download_and_load(self):
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(self.dataset, unzip=True)

        self.df = pd.read_csv(self.filename, nrows=self.nrows)
        return self.df


class MoleculeFeaturizer:
    """Convert SMILES strings into molecular descriptors."""

    def featurize(smiles: str) -> Optional[List[float]]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logging.warning(f"Failed to parse SMILES: {smiles}")
            return None
        return [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.RingCount(mol),
        ]

    @classmethod
    def transform_dataset(cls, df: pd.DataFrame) -> pd.DataFrame:
        df["features"] = df["SMILES"].apply(cls.featurize)
        invalid = df.loc[df["features"].isna(), "SMILES"].tolist()
        if invalid:
            logging.warning(f"Invalid SMILES filtered out: {invalid}")
        return df.dropna()

