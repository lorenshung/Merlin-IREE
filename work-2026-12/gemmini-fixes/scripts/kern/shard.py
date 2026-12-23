"""shard.py CASES_H I S OUT: keep every S-th case row, starting at I."""
import re, sys
src, i, s, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
L = open(src).read().split("\n")
rows = [l for l in L if '"module.' in l][i::s]
decl = [l for l in L if l.startswith("static const iree_hal_dim_t")]
used = set(re.findall(r"S\d+_\d+", " ".join(rows)))
decl = [d for d in decl if re.search(r"(S\d+_\d+)\[", d).group(1) in used]
open(out, "w").write("\n".join(decl + ["static const kcase_t CASES[] = {"] + rows + ["};", f"#define NCASES {len(rows)}", ""]))
