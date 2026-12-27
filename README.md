# mlkem-fips203-py

Implementacao em Python 3.13 puro (stdlib apenas, zero dependencias externas) do mecanismo de encapsulamento de chaves pos-quantico ML-KEM definido no padrao NIST FIPS 203 (agosto de 2024), acompanhada de um cofre de arquivos autenticado (`MLKMV1`) e CLI.

## Fundamentacao Tecnica

### Module Learning With Errors (MLWE)

O esquema opera no anel quociente polinomial $R_q = \mathbb{Z}_{3329}[X]/(X^{256} + 1)$. Uma chave publica codifica $\hat{t} = \hat{A}\hat{s} + \hat{e}$ (com $\hat{A} \in R_q^{k \times k}$ amostrada deterministicamente de $\rho$ via `SHAKE-128`, e $s, e \in R_q^k$ amostrados de uma distribuicao binomial centrada `CBD_eta`). Recuperar $s$ a partir de $(\rho, \hat{t})$ reduz-se ao problema MLWE em modulo de posto $k$.

### NTT Incompleta em $\mathbb{Z}_{3329}$

Como $q = 3329$ satisfaz $q - 1 = 2^8 \cdot 13$, nao existe raiz primitiva 512-esima da unidade em $\mathbb{Z}_q$; a raiz primitiva 256-esima $\zeta = 17$ permite fatorar $X^{256} + 1$ em 128 polinomios quadraticos irredutiveis:

$$X^{256} + 1 \equiv \prod_{i=0}^{127} \left(X^2 - \zeta^{2\cdot\text{BitRev}_7(i) + 1}\right) \pmod{3329}$$

Por parar na 7a camada (Algoritmos 9 e 10 do FIPS 203):

- `ntt` aplica borboletas Cooley-Tukey com $\zeta^{\text{BitRev}_7(k)} \bmod q$.
- `ntt_inv` aplica borboletas Gentleman-Sande e escala por $3303 \equiv 128^{-1} \pmod{3329}$.
- `multiply_ntts` realiza 128 multiplicacoes em grau 1 modulo $X^2 - \gamma_i$, onde $\gamma_i = \zeta^{2\cdot\text{BitRev}_7(i) + 1} \bmod q$ (Algoritmos 11 e 12).

### Compressao e Codificacao Inteiras

O padrao define `round(x) = floor(x + 1/2)` (ties-up). O `round()` padrao do Python usa arredondamento para o par mais proximo, o que erra casos como `Decompress_1(1) = 1665` (gerando `1664`). A implementacao em `mlkem/encoding.py` usa exclusivamente aritmetica inteira:

- `compress(x, d) = (((x % q) << d) + (q >> 1)) // q & ((1 << d) - 1)`
- `decompress(y, d) = (q * (y & ((1 << d) - 1)) + (1 << (d - 1))) >> d`

Como $q = 3329$ e impar, `compress` nunca encontra metade exata. Para validacao de chave publica (secao 7.2 do FIPS 203), `check_modulus_encoding` confirma `ByteEncode_12(ByteDecode_12(ek_pke)) == ek_pke`, rejeitando qualquer coeficiente $\ge 3329$.

### Transformacao de Fujisaki-Okamoto com Rejeicao Implicita

O `K-PKE` interno e apenas IND-CPA. A camada `ML-KEM` (Algoritmos 16 a 21) aplica a transformacao FO com rejeicao implicita para atingir IND-CCA2:

1. `KeyGen` armazena `dk = dk_pke || ek || H(ek) || z`, usando `H = SHA3-256` e `z` aleatorio de 32 bytes.
2. `Encaps` valida `ek`, deriva `(K, r) = G(m || H(ek))` com `G = SHA3-512` e cifra `m` com aleatoriedade `r`.
3. `Decaps` decifra `m'`, recalcula `(K', r') = G(m' || H(ek))`, calcula a chave de fallback `K_bar = J(z || c)` com `J = SHAKE-256`, re-encripta `c' = K-PKE.Encrypt(ek, m', r')` e compara `c` com `c'` via `hmac.compare_digest`.
4. A selecao final entre `K'` e `K_bar` e feita byte a byte por mascara de bits, sem lancar excecao quando `c` e adulterado.

## Conjuntos de Parametros FIPS 203

| Algoritmo | `k` | `eta1` | `eta2` | `du` | `dv` | `ek` (B) | `dk` (B) | `ct` (B) | `ss` (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ML-KEM-512` | 2 | 3 | 2 | 10 | 4 | 800 | 1632 | 768 | 32 |
| `ML-KEM-768` | 3 | 2 | 2 | 10 | 4 | 1184 | 2400 | 1088 | 32 |
| `ML-KEM-1024` | 4 | 2 | 2 | 11 | 5 | 1568 | 3168 | 1568 | 32 |

Constantes globais: `n = 256`, `q = 3329`, `zeta = 17`, `128^-1 mod q = 3303`.

## Formato do Cofre (`MLKMV1`)

`vault.py` encapsula um segredo com ML-KEM, deriva chaves independentes por separacao de dominio (`SHA3-256("MLKMV1:enc:" || pid || nonce || ss)` e `SHA3-256("MLKMV1:mac:" || pid || nonce || ss)`), cifra o conteudo em blocos CTR com `SHAKE-256` e autentica `header || ct || body` via `HMAC-SHA3-256` (Encrypt-then-MAC).

| Campo | Tamanho |
| --- | --- |
| Magic (`MLKMV1\x00\x00`) | 8 B |
| `param_id` (`1`, `2`, `3`) | 1 B |
| `flags` (`0`) | 1 B |
| `nonce` (`secrets.token_bytes`) | 16 B |
| `ct_len` (uint16 BE) | 2 B |
| `payload_len` (uint64 BE) | 8 B |
| `ct` (ciphertext ML-KEM) | 768 / 1088 / 1568 B |
| `body` (payload cifrado) | `payload_len` B |
| `tag` (`HMAC-SHA3-256`) | 32 B |

Se um bit de `ct` no cofre for alterado, `Decaps` produz `K_bar` diferente do segredo original e a verificacao HMAC falha com `hmac.compare_digest` antes de devolver qualquer byte decifrado.

## Estrutura do Projeto

- `mlkem/params.py` — constantes globais e definicoes de `ML-KEM-512`, `ML-KEM-768`, `ML-KEM-1024`.
- `mlkem/ntt.py` — `bit_rev7`, tabelas `ZETAS`/`GAMMAS`, `ntt`, `ntt_inv`, `base_case_multiply`, `multiply_ntts` e aritmetica de vetores/matrizes.
- `mlkem/encoding.py` — `compress`, `decompress`, `byte_encode`, `byte_decode` e verificacao de modulo.
- `mlkem/sampling.py` — `H`, `G`, `J`, `prf`, `sample_ntt` (`SHAKE-128` com `rho || j || i`) e `sample_poly_cbd`.
- `mlkem/kpke.py` — `kpke_keygen`, `kpke_encrypt`, `kpke_decrypt` (Algoritmos 13-15).
- `mlkem/kem.py` — `keygen_internal`, `encaps_internal`, `decaps_internal` e API publica com validacao de chaves.
- `mlkem/vault.py` — envelope autenticado `MLKMV1` em bytes e arquivos.
- `mlkem/cli.py` — subcomandos `keygen`, `encaps`, `decaps`, `seal`, `open`, `inspect`, `bench`.
- `tests/test_mlkem.py` — 25 testes unitarios com `unittest`.

## Uso pela CLI

```bash
python3 -m mlkem.cli keygen --alg ML-KEM-768 --out-prefix alice

python3 -m mlkem.cli encaps --ek alice.ek --ct msg.ct --ss sender.ss
python3 -m mlkem.cli decaps --dk alice.dk --ct msg.ct --ss receiver.ss

python3 -m mlkem.cli seal --ek alice.ek --in segredo.bin --out segredo.vault
python3 -m mlkem.cli inspect --in segredo.vault --json
python3 -m mlkem.cli open --dk alice.dk --in segredo.vault --out segredo.dec.bin

python3 -m mlkem.cli bench --alg ALL --iters 25
```

`keygen` e subcomandos que gravam segredo aplicam permissao `0600` no arquivo `.dk` e no segredo compartilhado quando o sistema operacional suporta `chmod`.

## Benchmark

Medido em Python 3.13.5 puro (`--iters 25`, sem extensoes C):

| Algoritmo | KeyGen (ms) | Encaps (ms) | Decaps (ms) | KeyGen/s |
| --- | ---: | ---: | ---: | ---: |
| `ML-KEM-512` | 1.31 | 2.01 | 2.81 | 760.9 |
| `ML-KEM-768` | 2.31 | 3.12 | 4.10 | 433.0 |
| `ML-KEM-1024` | 3.61 | 4.38 | 5.44 | 276.8 |

## Testes

```bash
python3 -m unittest discover -s tests -v
```

Os testes cobrem ida e volta da NTT, equivalencia entre `multiply_ntts` e convolucao negaciclica $O(n^2) \bmod (X^{256}+1)$, codificacao/decodificacao em $d \in \{1, 4, 5, 10, 11, 12\}$, arredondamento inteiro de `compress`/`decompress`, amostragem `SHAKE-128` e `CBD`, tamanhos exatos dos tres niveis FIPS 203, determinismo com seeds fixas, rejeicao implicita ao inverter um bit do ciphertext, rejeicao de `ek` com coeficiente $\ge 3329$, cofre `seal`/`open`/`inspect` com deteccao de adulteracao e fluxo completo via CLI.

## Licenca

MIT — 2026 Carlos.
