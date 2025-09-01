from dataset import KaggleDatasetLoader, MoleculeFeaturizer
from trainer import Trainer
from model import DrugLikeNN
from prepare import DatasetPreparer

loader = KaggleDatasetLoader(
        dataset="yanmaksi/big-molecules-smiles-dataset",
        filename="SMILES_Big_Data_Set.csv",
        nrows=10000,
    )
df = loader.download_and_load()
df["drug_like"] = (df["pIC50"] >= 6).astype(int)

# Preprocess data
data = MoleculeFeaturizer.transform_dataset(df[["SMILES", "drug_like"]])
preparer = DatasetPreparer()
X, y = preparer.prepare(data)

# Model & training
model = DrugLikeNN(X.shape[1])
trainer = Trainer(model, learn_rate=0.01)
trainer.train(X, y, test_fraction=0.2)
acc = trainer.evaluate(X, y)

print(f"Final Training Accuracy: {acc:.2f}")