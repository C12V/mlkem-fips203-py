# mlkem-fips203-py

[![CI](https://github.com/C12V/mlkem-fips203-py/actions/workflows/ci.yml/badge.svg)](https://github.com/C12V/mlkem-fips203-py/actions/workflows/ci.yml)

Implementação em Python 3.13 puro (stdlib apenas, zero dependências externas) do mecanismo de encapsulamento de chaves pós-quântico ML-KEM (NIST FIPS 203), do híbrido pós-quântico X-Wing (`draft-connolly-cfrg-xwing-kem`, X25519 + ML-KEM-768), de um cofre streaming multi-destinatario autenticado (`MLKMV2`, com leitura retrocompatível de `MLKMV1`) e CLI com auto-auditoria contra vetores oficiais.

## Fundamentacao Tecnica

### Module Learning With Errors (MLWE)

O esquema opera no anel quociente polinomial $R_q = \mathbb{Z}_{3329}[X]/(X^{256} + 1)$. Uma chave publica codifica $\hat{t} = \hat{A}\hat{s} + \hat{e}$ (com $\hat{A} \in R_q^{k \times k}$ amostrada deterministicamente de $\rho$ via `SHAKE-128`, e $s, e \in R_q^k$ amostrados da distribuição binomial centrada `CBD_eta`). Recuperar $s$ a partir de $(\rho, \hat{t})$ reduz-se ao problema MLWE em modulo de posto $k$.

### NTT Incompleta em $\mathbb{Z}_{3329}$

Como $q = 3329$ satisfaz $q - 1 = 2^8 \cdot 13$, não existe raiz primitiva 512-esima da unidade em $\mathbb{Z}_q$; a raiz primitiva 256-esima $\zeta = 17$ permite fatorar $X^{256} + 1$ em 128 polinomios quadraticos irredutiveis:

$$X^{256} + 1 \equiv \prod_{i=0}^{127} \left(X^2 - \zeta^{2\cdot\text{BitRev}_7(i) + 1}\right) \pmod{3329}$$

Por parar na 7a camada (Algoritmos 9 e 10 do FIPS 203):

- `ntt` aplica borboletas Cooley-Tukey com $\zeta^{\text{BitRev}_7(k)} \bmod q$.
- `ntt_inv` aplica borboletas Gentleman-Sande e escala por $3303 \equiv 128^{-1} \pmod{3329}$.
- `multiply_ntts` realiza 128 multiplicacoes em grau 1 modulo $X^2 - \gamma_i$, onde $\gamma_i = \zeta^{2\cdot\text{BitRev}_7(i) + 1} \bmod q$ (Algoritmos 11 e 12).

### Compressão, Codificacao e Validação FIPS 203 (Seções 7.2 e 7.3)

O padrão define `round(x) = floor(x + 1/2)` (ties-up). O `round()` padrão do Python usa ties-to-even, o que erra casos como `Decompress_1(1) = 1665`. `mlkem/encoding.py` usa exclusivamente aritmetica inteira:

- `compress(x, d) = (((x % q) << d) + (q >> 1)) // q & ((1 << d) - 1)`
- `decompress(y, d) = (q * (y & ((1 << d) - 1)) + (1 << (d - 1))) >> d`

Na validação de chaves:

- `validate_encapsulation_key` verifica tamanho e `check_modulus_encoding(ek, k)` (rejeita coeficientes $\ge 3329$).
- `validate_decapsulation_key` verifica tamanho, `check_modulus_encoding(ek, k)`, `check_modulus_encoding(dk_pke, k)` (rejeita coeficientes $\ge 3329$ em ambas as chaves mesmo com `H(ek)` recalculado) e integridade `H(ek)` via `hmac.compare_digest`.
- A API também expoe Seed-Key de 64 bytes (`d || z`, formato IETF LAMPS): `keygen_seed()` e `expand_decapsulation_key(seed64, params)`.

### Transformação de Fujisaki-Okamoto com Rejeicao Implicita

O `K-PKE` interno e apenas IND-CPA. A camada `ML-KEM` (Algoritmos 16 a 21) aplica a transformação FO com rejeicao implicita para atingir IND-CCA2:

1. `KeyGen` armazena `dk = dk_pke || ek || H(ek) || z`, usando `H = SHA3-256` e `z` aleatorio de 32 bytes.
2. `Encaps` válida `ek`, deriva `(K, r) = G(m || H(ek))` com `G = SHA3-512` e cifra `m` com aleatoriedade `r`.
3. `Decaps` decifra `m'`, recalcula `(K', r') = G(m' || H(ek))`, calcula `K_bar = J(z || c)` com `J = SHAKE-256`, re-encripta `c' = K-PKE.Encrypt(ek, m', r')` e compara `c` com `c'` via `hmac.compare_digest`.
4. A seleção entre `K'` e `K_bar` usa mascara aritmetica `mask = (-int(match)) & 0xFF` byte a byte, sem branch condicional nem excecao em ciphertext adulterado.

### Híbrido Pós-quântico `X-Wing` (`X25519 + ML-KEM-768`)

`mlkem/x25519.py` implementa a escada de Montgomery em $\mathbb{F}_{2^{255}-19}$ com estrutura uniforme (255 iteracoes e swap aritmetico), clamping da RFC 7748 e rejeicao de segredo compartilhado nulo (32 bytes zero, pontos de baixa ordem) em `x25519_shared`.

`mlkem/xwing.py` combina `ML-KEM-768` e `X25519` conforme `draft-connolly-cfrg-xwing-kem`:

- `xwing_keygen_derand(seed32)`: expande `SHAKE-256(seed32)` em 96 bytes `(d, z, sk_X)`, retorna `pk = pk_M || pk_X` (1216 B) e `sk = dk_M || sk_X || pk_X` (2464 B).
- `xwing_encaps_derand(pk, eseed64)`: separa `m = eseed64[:32]` e `ek_X = eseed64[32:]`, calcula `ct = ct_M || ct_X` (1120 B).
- `xwing_decaps(sk, ct)`: aceita tanto a chave expandida (2464 B) quanto a semente canônica de 32 bytes definida no draft.
- Combiner oficial:

$$\text{ss} = \text{SHA3-256}\left(ss_M \parallel ss_X \parallel ct_X \parallel pk_X \parallel \texttt{0x5c2e2f2f5e5c}\right)$$

## Conjuntos de Parâmetros

| Algoritmo | `k` | `eta1` | `eta2` | `du` | `dv` | `ek` (B) | `dk` (B) | `ct` (B) | `ss` (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ML-KEM-512` | 2 | 3 | 2 | 10 | 4 | 800 | 1632 | 768 | 32 |
| `ML-KEM-768` | 3 | 2 | 2 | 10 | 4 | 1184 | 2400 | 1088 | 32 |
| `ML-KEM-1024` | 4 | 2 | 2 | 11 | 5 | 1568 | 3168 | 1568 | 32 |
| `X-Wing` | 3 + X25519 | 2 | 2 | 10 | 4 | 1216 | 2464 (ou 32 seed) | 1120 | 32 |

Constantes ML-KEM: `n = 256`, `q = 3329`, `zeta = 17`, `128^-1 mod q = 3303`.

## Formato do Cofre (`MLKMV2` e Retrocompatibilidade `MLKMV1`)

`mlkem/vault.py` grava envelopes `MLKMV2` em streaming e continua abrindo e inspecionando arquivos legados `MLKMV1`:

- Suporta `ML-KEM-512`, `ML-KEM-768`, `ML-KEM-1024` e `X-Wing`, inclusive misturados no mesmo arquivo.
- Multi-destinatario (`1..65535`): gera uma `DEK` aleatoria de 32 bytes e encapsula uma entrada independente para cada chave publica com key commitment `HMAC-SHA3-256(wrap_mac_key, header || SHA3-256(aad) || entry_hdr || ct_i || wrapped_dek)`.
- Streaming em chunks autenticados de 64 KiB (`DEFAULT_CHUNK_SIZE = 65536`), cada um com contador `chunk_idx` (uint64 BE), flag `is_final` e tag `HMAC-SHA3-256` vinculada ao hash de transcricao `SHA3-256("MLKMV2:ctx:" || header || SHA3-256(aad) || SHA3-256(entries))`. Isso impede truncamento, reordenacao, duplicacao, adulteracao de AAD e bytes residuais após o ultimo chunk.
- XOR de keystream por bloco inteiro via `int.from_bytes(..., "little") ^ int.from_bytes(..., "little")`, evitando loops byte a byte em Python.

Cabeçalho `MLKMV2` (43 bytes): `magic` (`MLKMV2\x00\x00`, 8 B), `flags` (1 B), `recipient_count` (uint16 BE), `nonce` (16 B), `chunk_size` (uint32 BE), `aad_len` (uint32 BE), `payload_len` (uint64 BE).

## Limitacoes de Runtime (CPython)

Embora `decaps` utilize mascara aritmetica, comparacoes `hmac.compare_digest` e escada de Montgomery com estrutura fixa de 255 iteracoes, CPython não oferece garantia de tempo constante em nível de hardware (inteiros de precisão arbitraria, coletor de lixo e escalonamento do SÓ podem introduzir variacoes de timing). Para uso em producao com exposicao a canais laterais fisicos ou de rede, utilize implementações compiladas auditadas em C/Rust/assembly.

## Estrutura do Projeto

- `mlkem/params.py` — constantes globais e definicoes de `ML-KEM-512`, `ML-KEM-768`, `ML-KEM-1024`.
- `mlkem/ntt.py` — `bit_rev7`, tabelas `ZETAS`/`GAMMAS`, `ntt`, `ntt_inv`, `base_case_multiply`, `multiply_ntts` e aritmetica de vetores/matrizes.
- `mlkem/encoding.py` — `compress`, `decompress`, `byte_encode`, `byte_decode` e `check_modulus_encoding`.
- `mlkem/sampling.py` — `H`, `G`, `J`, `prf`, `sample_ntt` (`SHAKE-128`) e `sample_poly_cbd`.
- `mlkem/kpke.py` — `kpke_keygen`, `kpke_encrypt`, `kpke_decrypt` (Algoritmos 13-15).
- `mlkem/kem.py` — `keygen_internal`, `encaps_internal`, `decaps_internal`, Seed-Key (`keygen_seed`, `expand_decapsulation_key`) e validação FIPS 203.
- `mlkem/x25519.py` — escada de Montgomery RFC 7748 com clamping e rejeicao de pontos de baixa ordem.
- `mlkem/xwing.py` — KEM híbrido `X-Wing` (`X25519 + ML-KEM-768`) e combiner oficial.
- `mlkem/vault.py` — cofre streaming multi-destinatario `MLKMV2` e leitura legada `MLKMV1`.
- `mlkem/audit.py` — KATs FIPS 203 ACVP, vetores RFC 7748, KATs X-Wing CFRG, qui-quadrado CBD e Welch t-test de timing.
- `mlkem/cli.py` — subcomandos `keygen`, `encaps`, `decaps`, `seal`, `open`, `inspect`, `bench`, `audit`.
- `tests/vectors/nist_fips203_acvp.json` — vetores oficiais `usnistgov/ACVP-Server` FIPS 203.
- `tests/vectors/xwing_cfrg_vectors.json` — vetores oficiais `draft-connolly-cfrg-xwing-kem`.
- `tests/test_mlkem.py` — 43 testes unitários e adversariais com `unittest`.

## Uso pela CLI

```bash
python3 -m mlkem.cli keygen --alg ML-KEM-768 --out-prefix alice --seed alice.seed
python3 -m mlkem.cli keygen --alg X-Wing --out-prefix bob

python3 -m mlkem.cli encaps --ek alice.ek --ct msg.ct --ss sender.ss
python3 -m mlkem.cli decaps --dk alice.dk --ct msg.ct --ss receiver.ss
python3 -m mlkem.cli decaps --dk alice.dk --ct msg.ct --ss receiver.ss --show-secret

python3 -m mlkem.cli seal --ek alice.ek --ek bob.ek --aad "projeto-v2" --in segredo.bin --out segredo.vault
python3 -m mlkem.cli inspect --in segredo.vault --json
python3 -m mlkem.cli open --dk bob.dk --aad "projeto-v2" --in segredo.vault --out segredo.dec.bin

python3 -m mlkem.cli audit
python3 -m mlkem.cli bench --alg ALL --iters 20
```

Arquivos secretos (`.dk`, `--seed`, `--ss`) são abertos atomicamente com `os.open(..., os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)` seguido de `os.fchmod(fd, 0o600)`. Quando `--ss` e informado em `encaps` ou `decaps`, o segredo em hexadecimal não e impresso no stdout sem `--show-secret`.

## Auditoria e Benchmark

Saída de `python3 -m mlkem.cli audit` em Python 3.13 puro:

```text
[PASS] FIPS-203 ACVP KAT: 12/12
[PASS] RFC-7748 X25519: 12/12
[PASS] IETF CFRG X-Wing KAT: 3/3
[PASS] CBD Chi-Squared: eta2=2.8423 (<= 18.47), eta3=4.4414 (<= 22.46)
[PASS] Welch t-test (decaps valid vs tampered): valid=4.475ms tampered=4.473ms t=0.86 (rounds=60)
note: informational only; CPython bigints, GC and OS scheduling are not constant-time
```

Benchmark (`--iters 20`, Python 3.13 puro, sem extensões C):

| Algoritmo | KeyGen (ms) | Encaps (ms) | Decaps (ms) | KeyGen/s |
| --- | ---: | ---: | ---: | ---: |
| `ML-KEM-512` | 1.30 | 2.00 | 3.08 | 771.0 |
| `ML-KEM-768` | 2.17 | 3.05 | 4.57 | 460.9 |
| `ML-KEM-1024` | 3.20 | 4.29 | 6.21 | 312.7 |
| `X-Wing` | 3.06 | 5.19 | 5.47 | 326.3 |

## Testes

```bash
python3 -m unittest discover -s tests -v
```

Os 43 testes cobrem ida e volta da NTT, convolucao negaciclica, codificacao e arredondamento inteiro, amostragem `SHAKE-128`/`CBD`, todos os 12 vetores oficiais NIST ACVP FIPS 203, Seed-Key 64 bytes, rejeicao de coeficientes $\ge 3329$ em `ek` e `dk_pke` (inclusive com `H(ek)` recalculado), vetores RFC 7748 (incluindo 1 e 1000 iteracoes e rejeicao de pontos de baixa ordem), os 3 vetores oficiais IETF CFRG X-Wing, rejeicao implicita híbrida, cofre streaming `MLKMV2` multi-destinatario com AAD e detecção de truncamento/reordenacao/trailing, retrocompatibilidade `MLKMV1`, permissoes `0600` atomicas e `cli audit`.

## Licença

Apache License 2.0 — Copyright (c) 2026 Carlos (C12V). Consulte [LICENSE](LICENSE) e [NOTICE](NOTICE).
