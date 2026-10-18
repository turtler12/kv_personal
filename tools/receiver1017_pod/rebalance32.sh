#!/usr/bin/env bash
# move 1.7B->32B rest evals from gpu2 to gpu0 / gpu1, ahead of the 4B-source fits
cd /root/rs/q
exec 7>lock0 8>lock1 9>lock2; flock 7; flock 8; flock 9
A0='^m32B_(math500|bcb|offqa_short|offqa_long)\b'; A1='^m32B_(longhealth_test_think|longbench2_28k_think|bamboo_paperqa_16k_think)\b'
grep -E "$A0" gpu2.txt > mv0; grep -E "$A1" gpu2.txt > mv1; grep -vE "$A0|$A1" gpu2.txt > k2; cp k2 gpu2.txt
{ grep -v '^fit_4Bsrc' gpu0.txt; cat mv0; grep '^fit_4Bsrc' gpu0.txt; } > n0; cp n0 gpu0.txt
{ grep -v '^fit_4Bsrc' gpu1.txt; cat mv1; grep '^fit_4Bsrc' gpu1.txt; } > n1; cp n1 gpu1.txt
for g in 0 1 2 3; do echo "gpu$g: $(cut -f1 gpu$g.txt | tr '\n' ' ')"; done
