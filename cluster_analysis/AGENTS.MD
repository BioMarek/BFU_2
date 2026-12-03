# Rca3_R3 centromeric analysis

### Description
- the project includes file out_hor.rawTOP5b_rc.fa which contains centromeric repeat sequences in fasta format
- sequences has name like this R1L3::2867492-2867968::+ nHOR-1_2_3::rHOR-2_3_1 where R1...R5 is type of sequence
- R1, R2, R3 are active repeats while R4 and R5 are inactive
- the inactive R4 and R5 contains single nucleotide mutations
- there are two groups G1 containing R1, R2, R3 which should be similar to each other and other group is G2 containing R4 and R5.
- L1 means that sequence is monomer, L2 is dimer, L3 is trimer
- there are two scripts gemini-code-1793024519427.r and gemini-code-1793024521722.r that attempted to analyze the sequences

### Goal of the project
- we need to do cluster analysis and divide sequences into clusters based on their length and number of mutations
- the number of mutations should be measured as difference from consensus sequence
- goal is to find similarities or differences between G1 and G2
- we have hypothesis that we can divide G1 and G2 into two clusters based on length and number of SNPs
- output of the script should be plot

### Info
- use virtual environment located at /home/marek/marek/programming/BFU/BFU_2/.venv
