import csv
import tempfile
import shutil

path = "Housing_bkp.csv"
temp_file = "tempfile.csv"

def encodage_donnees():
    # encode les données du dataset
    with open(temp_file, "w", newline="", delete=False) as temp:
        with open(path, newline="") as f:
            reader = csv.reader(f)
            rows = list(reader)
            writer = csv.writer(temp)
            encode_bin = {'yes':1, 'no':0}
            encode_text = {'semi-furnished':0.5, 'furnished':1, 'unfurnished':0}
            colonnes = [5, 6, 7, 8, 9, 11]
            for i, row in enumerate(rows):
                for j in colonnes:
                    row[j] = encode_bin[row[j]]
                row[12] = encode_text[row[12]]
                writer.writerow(row)
    shutil.move(temp_file, path)




