from __future__ import annotations
from typing import Dict, Any, List, Tuple, Set
from pathlib import Path
import xml.etree.ElementTree as ET


def _get_text(elem: ET.Element, name: str) -> str | None:
    for inf in elem.findall("infon"):
        if inf.get("key") == name:
            return (inf.text or "").strip()
    return None


def parse_bioc_file(file_path: Path) -> List[Dict[str, Any]]:
    """
    Parse a BioC XML file and return a list of document dicts with:
    - sentences: list of dicts {offset:int, text:str}
    - mentions: list of dicts {sent_id:int, entity_idx:int}
      (entity_idx refers to index in entities list)
    - entities: list of concept ids (MeSH identifiers)
    - pairs: list of ((chem_node_idx, dis_node_idx), label:int)

    This function generates negative pairs by enumerating all chemical-disease
    concept combinations not present in the positive relation set.
    """
    docs: List[Dict[str, Any]] = []
    tree = ET.parse(str(file_path))
    root = tree.getroot()

    for doc in root.findall("document"):
        # Collect sentences with offsets
        sentences: List[Dict[str, Any]] = []
        for passage in doc.findall("passage"):
            p_offset_e = passage.find("offset")
            p_text_e = passage.find("text")
            p_offset = int(p_offset_e.text) if p_offset_e is not None and p_offset_e.text else 0
            p_text = p_text_e.text or ""

            sent_elems = passage.findall("sentence")
            if sent_elems:
                for s in sent_elems:
                    s_offset_e = s.find("offset")
                    s_text_e = s.find("text")
                    s_offset = int(s_offset_e.text) if s_offset_e is not None and s_offset_e.text else p_offset
                    s_text = s_text_e.text or ""
                    sentences.append({"offset": s_offset, "text": s_text})
            else:
                # Treat the passage as a single sentence fallback
                sentences.append({"offset": p_offset, "text": p_text})

        # Build annotation map: id -> {type, concept_id, location(offset,length)}
        ann_map: Dict[str, Dict[str, Any]] = {}
        # Document-level annotations
        for ann in doc.findall("annotation"):
                ann_id_e = ann.find("id")
                ann_id = ann_id_e.text if ann_id_e is not None and ann_id_e.text else None
                if not ann_id:
                    continue
                a_type = _get_text(ann, "type")
                # concept id may be under 'identifier' or 'MESH'
                concept_id = _get_text(ann, "identifier") or _get_text(ann, "MESH")
                loc_e = ann.find("location")
                offset = int(loc_e.get("offset")) if loc_e is not None and loc_e.get("offset") else None
                length = int(loc_e.get("length")) if loc_e is not None and loc_e.get("length") else None
                ann_map[ann_id] = {
                    "type": a_type,
                    "concept_id": concept_id,
                    "offset": offset,
                    "length": length,
                }
        # Passage-level annotations
        for passage in doc.findall("passage"):
            for ann in passage.findall("annotation"):
                ann_id_e = ann.find("id")
                ann_id = ann_id_e.text if ann_id_e is not None and ann_id_e.text else None
                if not ann_id:
                    continue
                a_type = _get_text(ann, "type")
                concept_id = _get_text(ann, "identifier") or _get_text(ann, "MESH")
                loc_e = ann.find("location")
                offset = int(loc_e.get("offset")) if loc_e is not None and loc_e.get("offset") else None
                length = int(loc_e.get("length")) if loc_e is not None and loc_e.get("length") else None
                ann_map[ann_id] = {
                    "type": a_type,
                    "concept_id": concept_id,
                    "offset": offset,
                    "length": length,
                }

        # Build positive CID relations: set of (chem_concept, dis_concept)
        positive_pairs: Set[Tuple[str, str]] = set()
        def collect_relations(container: ET.Element):
            for rel in container.findall("relation"):
                # Two formats occur in CDR: 1) nodes referencing annotations; 2) infon keys for Chemical/Disease.
                chem_id = _get_text(rel, "Chemical")
                dis_id = _get_text(rel, "Disease")
                if chem_id and dis_id:
                    positive_pairs.add((chem_id, dis_id))
                    continue
                # Fallback: nodes with roles
                chem_id_node = None
                dis_id_node = None
                for node in rel.findall("node"):
                    role = node.get("role") or ""
                    refid = node.get("refid")
                    ann = ann_map.get(refid or "")
                    if not ann:
                        continue
                    rl = role.lower()
                    if rl.startswith("chem") or rl == "chemical":
                        chem_id_node = ann.get("concept_id")
                    elif rl.startswith("dis") or rl == "disease":
                        dis_id_node = ann.get("concept_id")
                if chem_id_node and dis_id_node:
                    positive_pairs.add((chem_id_node, dis_id_node))

        # Document-level and passage-level relations
        collect_relations(doc)
        for passage in doc.findall("passage"):
            collect_relations(passage)

        # Entities: collect unique concept IDs for chemicals and diseases
        chemicals: List[str] = []
        diseases: List[str] = []
        for ann in ann_map.values():
            cid = ann.get("concept_id")
            a_type = (ann.get("type") or "").lower()
            if not cid:
                continue
            if "chem" in a_type:
                if cid not in chemicals:
                    chemicals.append(cid)
            elif "dis" in a_type:
                if cid not in diseases:
                    diseases.append(cid)

        # Global entities list (concept ids)
        entities: List[str] = chemicals + diseases

        # Mentions: assign sent_id based on annotation offsets and map to entity_idx
        def find_sent_id(offset: int | None) -> int:
            if offset is None:
                return 0
            for idx, s in enumerate(sentences):
                s_off = s["offset"]
                s_len = len(s["text"] or "")
                if s_off <= offset < s_off + s_len:
                    return idx
            return max(0, len(sentences) - 1)

        mentions: List[Dict[str, Any]] = []
        for ann in ann_map.values():
            cid = ann.get("concept_id")
            if not cid:
                continue
            # Determine entity index in global list
            if cid in chemicals:
                e_idx = chemicals.index(cid)
            elif cid in diseases:
                e_idx = len(chemicals) + diseases.index(cid)
            else:
                continue
            sent_id = find_sent_id(ann.get("offset"))
            mentions.append({"sent_id": sent_id, "entity_idx": e_idx})

        # Build labeled pairs over all chemical-disease combinations
        M = len(mentions)
        C = len(chemicals)
        D = len(diseases)
        pairs: List[Tuple[Tuple[int, int], int]] = []
        for i in range(C):
            for j in range(D):
                chem_cid = chemicals[i]
                dis_cid = diseases[j]
                label = 1 if (chem_cid, dis_cid) in positive_pairs else 0
                c_node = M + i
                d_node = M + C + j
                pairs.append(((c_node, d_node), label))

        doc_dict = {
            "mentions": mentions,
            "entities": list(range(len(entities))),  # indices suffice downstream
            "sentences": list(range(len(sentences))),
            "pairs": pairs,
        }

        docs.append(doc_dict)

    return docs


def load_cdr_split(dataset_root: Path, split: str) -> List[Dict[str, Any]]:
    """Load documents for a split: 'Training', 'Development', or 'Test'."""
    # Try common directory layouts
    candidates = [
        dataset_root / "CDR_Data" / "CDR.Corpus.v010516",
        dataset_root / "CDR_Data" / "CDR_Data" / "CDR.Corpus.v010516",
    ]
    corpus_dir = None
    for cand in candidates:
        if cand.exists():
            corpus_dir = cand
            break
    if corpus_dir is None:
        raise FileNotFoundError(f"Could not locate CDR.Corpus.v010516 under {dataset_root}/CDR_Data")
    file_map = {
        "Training": corpus_dir / "CDR_TrainingSet.BioC.xml",
        "Development": corpus_dir / "CDR_DevelopmentSet.BioC.xml",
        "Test": corpus_dir / "CDR_TestSet.BioC.xml",
    }
    path = file_map.get(split)
    if not path or not path.exists():
        raise FileNotFoundError(f"BioC file for split '{split}' not found at {path}")
    return parse_bioc_file(path)
