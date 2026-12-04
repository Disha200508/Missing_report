"""Re-compute every stored face embedding with the CURRENT face model, then re-run matching.

Run this once after switching models (e.g. after dropping in arcface_model.pt):
    cd backend && python reembed.py            # re-embed + re-match
    cd backend && python reembed.py --dry-run  # only report what would happen

Embeddings from two different models live in different spaces; comparing a new ArcFace
embedding with an old ResNet-18/FaceNet one gives meaningless distances.
Existing match records are kept (with their review status); new probable matches are added.
"""
import argparse
import os
import tempfile

from app import db, get_engine, to_vec, create_matches, _load_photo_bytes_for_doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-rematch", action="store_true")
    a = ap.parse_args()

    d, eng = db(), get_engine()
    print(f"model: {getattr(eng, 'backbone_name', type(eng.model).__name__)}  threshold={eng.threshold:.3f}")
    stats = {}
    for coll in ("missing_persons", "sightings"):
        ok = fail = 0
        for doc in d[coll].find({}, {"_id": 1, "id": 1, "photo": 1, "photo_bytes": 1}):
            data = _load_photo_bytes_for_doc(doc)
            if not data:
                fail += 1
                continue
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp.write(data)
                path = tmp.name
            try:
                emb = eng.embed(path)
                if not a.dry_run:
                    d[coll].update_one({"_id": doc["_id"]}, {"$set": {"embedding": to_vec(emb),
                                                                     "embedding_model": eng.backbone_name}})
                ok += 1
            except Exception as e:
                print(f"  {coll} id={doc.get('id')}: {e}")
                fail += 1
            finally:
                os.remove(path)
        stats[coll] = (ok, fail)
        print(f"{coll}: re-embedded {ok}, failed {fail}")

    if not a.dry_run and not a.no_rematch:
        n = 0
        for c in d.missing_persons.find({"status": {"$ne": "Closed"}, "embedding": {"$ne": None}}, {"id": 1}):
            n += create_matches(case_id=c["id"]) or 0
        print(f"re-matching done, new probable matches: {n}")


if __name__ == "__main__":
    main()
