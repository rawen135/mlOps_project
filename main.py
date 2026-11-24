"""Point d'entrée CLI : python main.py --train --save --evaluate"""

import argparse
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    export_clusters,
)


def main():
    p = argparse.ArgumentParser(description="Pipeline de segmentation Adult (K-Means)")
    p.add_argument("--data", default="adult.data", help="chemin de adult.data")
    p.add_argument(
        "--model", default="kmeans_model.joblib", help="fichier modèle (.joblib)"
    )
    p.add_argument("--k", type=int, default=4, help="nombre de clusters")
    p.add_argument("--prepare", action="store_true", help="préparer les données")
    p.add_argument("--train", action="store_true", help="entraîner le modèle")
    p.add_argument(
        "--save",
        "--sauvegarde",
        dest="save",
        action="store_true",
        help="sauvegarder le modèle entraîné (nécessite --train)",
    )
    p.add_argument("--load", action="store_true", help="charger le modèle sauvegardé")
    p.add_argument("--evaluate", action="store_true", help="évaluer le modèle")
    p.add_argument("--export", action="store_true", help="exporter les clusters en CSV")
    p.add_argument(
        "--all",
        action="store_true",
        help="tout exécuter : prepare, train, save, evaluate, export",
    )
    args = p.parse_args()

    if args.all:
        args.prepare = args.train = args.save = args.evaluate = args.export = True

    if not any(
        [args.prepare, args.train, args.save, args.load, args.evaluate, args.export]
    ):
        p.print_help()
        return
    if args.save and not args.train:
        p.error("--save nécessite --train (rien à sauvegarder sinon)")
    if args.train and args.load:
        p.error("--train et --load sont incompatibles (choisis l'un des deux)")

    df, X, scaler = prepare_data(args.data)
    if args.prepare:
        print(f"Données prêtes : {X.shape}")

    model = None
    if args.train:
        model = train_model(X, args.k)
        print(f"Modèle entraîné (k={args.k})")
        if args.save:
            save_model(model, scaler, args.model)
        else:
            print("Modèle non sauvegardé (ajoute --save pour le sauvegarder)")
    elif args.load:
        model = load_model(args.model)["model"]
        print(f"Modèle chargé : {args.model}")

    if args.evaluate or args.export:
        if model is None:  # ni --train ni --load : chargement auto
            model = load_model(args.model)["model"]
            print(f"Modèle chargé automatiquement : {args.model}")
        if args.evaluate:
            evaluate_model(model, X)
        if args.export:
            export_clusters(df, model.labels_)


if __name__ == "__main__":
    main()
