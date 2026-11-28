import sys
import main
from main import call

# nom court -> (nom long, type, contrainte, valeur par défaut)
OPTIONS = {
    "-r": ("ratio", float, lambda v: 0 < v < 1, 0.7),
    "-s": ("steps", int, lambda v: v >= 1, 10000),
    "-f": ("feature", int, lambda v: 1 <= v <= 12, 12),
    "-a": ("alpha", float, lambda v: v > 0, 0.1),
    "-p": ("profondeur", int, lambda v: v >= 1, 1),
}


def parse_args(argv: list[str]) -> dict[str, object]:
    """Parse argv et retourne {nom_long: valeur}.

    Une option sans valeur, non convertible, ou hors contrainte
    retombe sur sa valeur par défaut.
    """
    values = {long: default for long, _, _, default in OPTIONS.values()}

    i = 0
    while i < len(argv):
        opt = argv[i]
        if opt not in OPTIONS:
            print(f"Option inconnue : '{opt}'. Options : {', '.join(OPTIONS)}")
            i += 1
            continue

        long, tp, constraint, default = OPTIONS[opt]
        i += 1
        if i >= len(argv):
            print(f"Valeur manquante pour '{opt}', défaut : {default}")
            continue

        try:
            v = tp(argv[i])
        except ValueError:
            print(f"'{argv[i]}' n'est pas un {tp.__name__} valide pour '{opt}', défaut : {default}")
            i += 1
            continue

        if not constraint(v):
            print(f"'{v}' hors bornes pour '{opt}', défaut : {default}")
        else:
            values[long] = v
        i += 1

    return values


def main() -> dict[str, object]:
    p = parse_args(sys.argv[1:]) # paramètres pour appeler le programme
    print(f"Paramètres : {p}")
    call(p) # fonction de ML2.py


if __name__ == "__main__":
    main()
