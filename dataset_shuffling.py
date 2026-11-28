import csv
from random import randint
import sys



def shuffle():
    datasetfile = "Housing_bkp.csv"
    arg = sys.argv[1:]
    if len(arg) < 1:
        n = 10
    else:
        n = sys.argv[1]
        n = int(n)
    if n < 1:
        print("The number of file must be a positive number, not null. Choosing 1 file by default")
        n = 1
    files = [f"Housing_shuffle{i+1}.csv" for i in range(0,n)]
    print(files)
    for file in files:
        with open(file, "w", newline="") as tmp:
            with open(datasetfile, newline="") as f:
                reader = csv.reader(f)
                writer = csv.writer(tmp)
                rows = list(reader)
                setlen = len(rows)
                if setlen < 2:
                    print("Dataset too short")
                    quit()
            
                for i in range(setlen):
                    c1 = randint(0, setlen-1)
                    c2 = randint(0, setlen-1)
            
                    while c1 == c2:
                        c1 = randint(0, setlen-1)
                        c2 = randint(0, setlen-1)
                    # permutation
                    rows[c1], rows[c2] = rows[c2], rows[c1]

                #ecriture
                writer.writerows(rows)


def main():
    try:
        shuffle()   
    except IndexError:
        print("Usage : 'python3 dataset_shuffling.py nbFiles'")
    except TypeError:
        print("Bad type error, the parameter is asking the number (int) of files to create.")
    except ValueError:
        print("Bad type error, the parameter is asking the number (int) of files to create.")

if __name__ == "__main__":
    main()
