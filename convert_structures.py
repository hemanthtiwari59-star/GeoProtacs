import pandas as pd
import os
from openbabel import pybel, openbabel
openbabel.obErrorLog.SetOutputLevel(0)


output_base = "data/mol2_files/"


def smiles_to_mol2_file(smiles, prefix, compound_id):
    output_relative_path = f"{prefix}_{compound_id}.mol2"
    output_path = os.path.join(output_base, output_relative_path)

    mol = pybel.readstring("smi", smiles)
    mol.make3D()
    mol.write("mol2", output_path, overwrite=True)


def main():
    df = pd.read_csv('data/1979_samples.csv')
    os.makedirs(output_base, exist_ok=True)
    for _, row in df.drop_duplicates("compound id").iterrows():
        for column, prefix in (("linker_smiles", "linker"), ("warhead_smiles", "warhead"),
                               ("e3_ligase_smiles", "e3_ligand")):
            smiles_to_mol2_file(row[column], prefix, row["compound id"])
    print("Structure conversion complete.")


if __name__ == "__main__":
    main()
