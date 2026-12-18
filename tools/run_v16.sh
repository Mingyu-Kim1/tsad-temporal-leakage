#!/usr/bin/env bash
# Raw-time rescoring of manuscript v16 (no training, CPU only). Needs work/data/ (raw datasets) and the
# score dumps under work/jobs_out/final/*/scores_dump, which are not in the repository (size); the
# stored outputs of this pipeline are in work/ and are checked by tools/verify_paper_numbers.py.
set -e
cd "$(dirname "$0")/.."
python run.py make_time_masks.py                                   # -> time_masks.npz, time_mask_check.csv
for g in "1.0 _v16" "2.0 _g2L_v16" "5.0 _g5L_v16"; do
  set -- $g
  python run.py final_36_rescore_timeidx.py --gap-mult "$1" --tag "$2"   # -> results_rescored$2.csv
  python run.py final_36_rescore_timeidx.py --gap-mult "$1" --tag "${2/_v16/_smd_v16}" \
      --dumps jobs_out/final/S2_dump_smd/scores_dump --results jobs_out/final/S2_dump_smd/results.csv
done
python run.py s5_rescore_v16.py                                    # -> s5_rescored_v16.csv (Table 13)
python run.py a4_rank_v16.py results_rescored.csv results_a4_v16 0,1,2,3,4   # -> results_a4_v16/ (Table 11)
python run.py check_v16_rescore.py results_rescored_v16.csv core_results_seed15/results_rescored.csv
