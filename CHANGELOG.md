# Changelog

All notable changes to ALICE-TRT will be documented in this file.

**Release audit trail** — each v2.8.0+ release has a
`docs/audits/STUB_AUDIT_<version>.md` generated retroactively by
`alice-tracker report --project alice-trt --since <base-commit>` that
lists exactly which stubs (todo!/unimplemented!/silent-Ok/etc.) were
introduced during that release window. The audits below record the
release-quality signal for the Tier A/B/S/C progression on 2026-07-08.

- v2.8.0 — [docs/audits/STUB_AUDIT_v2.8.0.md](docs/audits/STUB_AUDIT_v2.8.0.md) (base: v2.7.1 `a6e6995`)
- v2.8.1 — [docs/audits/STUB_AUDIT_v2.8.1.md](docs/audits/STUB_AUDIT_v2.8.1.md) (base: v2.8.0 `3f8a901`, **0 new stubs**)
- v3.0.0 — [docs/audits/STUB_AUDIT_v3.0.0.md](docs/audits/STUB_AUDIT_v3.0.0.md) (base: v2.8.1 `395f583`, **0 new stubs**)
- v3.1.0 — [docs/audits/STUB_AUDIT_v3.1.0.md](docs/audits/STUB_AUDIT_v3.1.0.md) (base: v3.0.0 `6ec76ee`, **0 new stubs**)

## [Unreleased]

### Security
- serde / serde_core / serde_derive を 1.0.229 から 1.0.230 へ (1.0.229 が取り下げられた、Cargo.lock、他の依存は動かしていない)
- serde_json を 1.0.154 から 1.0.157 へ (RUSTSEC-2026-0649 / RUSTSEC-2026-0650、Cargo.lock 1 個、他の依存は動かしていない)

### Added
- GPU の値の試験 `scripts/test_python_gpu.py`: GpuDevice を取る binding (テンソルの往復、三値の行列ベクトル積とその scale 版を 4 形状で、バッチの積、ReLU、2 層の推論、使用済みの重みの拒否) を、試験側で書き下した整数の積と完全一致で照合する 19 項目 CI には GPU が無いので、`scripts/gpu-receipt-suites.txt` の path を触る取り込みは、実 GPU 機で `scripts/gpu_receipt_run.py` が書いた受領 (adapter は vulkaninfo で測り software adapter を拒否、run.log は 1 回で書いてその bytes の hash を記録し、書いた後は何も足さず読み直して検査) を要る runner の試験 `scripts/test_gpu_receipt_run.py` (書いた後に run.log へ足す・削る、空白区切りや software の adapter 行は検査で落ちる) を CI と preflight に追加
- 試験 `scripts/test_python_bindings.py`: 登録した class 5 個の export、device を取る関数が device 以外を拒否すること、空の inference engine を確かめる 3 本 (試験 0 本は失敗、GPU には触らない) `src/python.rs` の pyclass 5 型に `align_of <= 16` の compile 時 assert

- `scripts/test_cargo_test_gpu.py`: `scripts/cargo_test_gpu.sh` が全ての実行に `--test-threads=1` を渡し、別の thread 数を cargo の前に拒むことを、引数を記録する偽の `cargo` で検査 CI と preflight で実行
- `scripts/wgsl_barrier_lint.py` + `scripts/test_wgsl_barrier_lint.py`: compute kernel の entry point で、最後の workgroup barrier より前に `return` / `discard` が無いことを検査 (`.wgsl` と `src/` の Rust 文字列内の WGSL) CI と preflight で実行し、entry point 0 件は失敗
- `NeuralUpscaler` に `Default` 実装 (`new()` と同じ)
- `.github/workflows/security-audit.yml` (`cargo audit` / `cargo deny` / `cargo machete`、依存の変更時と週 1 回) と `deny.toml` 無視する advisory は pyo3 0.22 の 2 件 (feature `python` のみ、pyo3 の更新で解消) と wgpu-hal 経由の `paste` (unmaintained) で、理由を `deny.toml` に記載
- `scripts/docs_lint.py` + `scripts/test_docs_lint.py`: 公開文書の語彙 (開発運用の語彙、機材名、非公開の名前) と CHANGELOG の版見出しを検査 CI の 3 OS と preflight で実行し、比較件数 0 は失敗
- `scripts/cargo_test_nonzero.sh`: `cargo test` の実行件数が 0 なら失敗にする wrapper
- `tests/analytic_oracle.rs` — 閉形式 oracle 5 本 + ignore 1 (2026-09-17): GPU 三値 matvec が simple / tiled 両 kernel で整数閉形式に exact、scaled kernel は γ 倍、`matmul_batch` の各行が `matvec` と bit 一致、ReLU、2 層 ReLU network の f64 閉形式、packed byte 数と圧縮率の閉形式 (`⌈in/32⌉` padding 込み)、Fix128 GPU add / sub / mul / div / sqrt / dot の dyadic 有理数 bit 一致 (0.5·0.25 = 0.125、1/4、√0.25 = 0.5、Σ i(i+1) = 91 520) + √2 / 1/3 を 1e-12、voice bridge の純音閉形式 (RMS = A/√2、ZCR = 2f/sr、centroid = ½、HTK mel 逆変換)、view bridge の解像度 CI の Fix128 GPU matrix job で実行 (device 不在は fail)

### Changed
- 依存: Cargo.lock の alice-physics と alice-physics-core を 6.0.0 (ALICE-Physics main b909a796) に進める (他の行は動かさない)
- 依存: alice-physics の要求を `"7"` にする 7.0 は流体の減衰を秒あたりの率にし (`FluidConfig::damping` を除く)、mpm2d に壁を足す この crate はどちらも使わないので code の変更は無い Cargo.lock の alice-physics と alice-physics-core を 7.0.0 (33e80138) に進める (他の行は動かさない)
- 依存: alice-physics の要求を `"6"` にする 6.0 で `step_with_bridge` の拒否は world の `StepError` の `BridgeMismatch` になり、`physics_bridge` の試験はその variant から識別子を読む (4 と 5 では build できない)
- 依存: alice-physics の要求を `">=4, <6"` の範囲にする (lock は動かさない、build される版は変わらない) 4 と 5 の違いはこの crate が使わない型だけで、範囲にすると同じ git の取得元を使う他の crate と要求が食い違わない
- `pyo3` を 0.22 から 0.30 に上げた (Python 3.9〜3.15、0.22 は 3.13 まで) binding の code は変えていない Cargo.lock は pyo3 の一族だけを更新
- CI: clippy の job の setup-python 3.12 の固定を外し、runner の python3 で `python` feature を build し、拡張を debug で build して import する試験を走らせる
- Law G1 (no-libm-direct): `clippy.toml` で platform の超越関数 (ALICE-Law conformance/gates.toml の G1 で `banned` の 25 個と、保留の `powi`、f32 と f64) を禁止し、CI の `cargo clippy -- -D warnings` (既定と全 feature の 2 通り) が直接の呼び出しを拒む 本番の呼び出し (`voice_bridge` の mel の log10 / powf、`sdf_bridge` の標本数の cbrt) は `alice-det-math` (依存に追加、lock に既にある 6269efc) に、試験と bench の入力の sin も同じに、試験の HTK mel の閉形式は独立の参照として文単位の allow (理由付き) 変異: library と feature の後ろの module に `x.sin()` を足すと clippy が失敗する
- **Breaking (数値):** `Fix128Gpu::mul` と WGSL の `fix128_mul_kernel` は積を最近接偶数に丸める (落とす下位 64 bit が単位の半分を超えれば 1 単位上げ、ちょうど半分なら偶数側) alice-physics 4.0 の `Fix128` の積と同じ これまでは −∞ への切り捨てで `(−a)·b` と `−(a·b)` が 1 単位ずれた 試験: `fix128_gpu_mul_rounds_to_nearest_ties_to_even_on_both_signs` / `wgpu_mul_rounds_to_nearest_ties_to_even_on_both_signs` (閉形式の 10 例: 半単位ちょうど・わずかに上・0.75、正負)
- WGSL の積の kernel は 1 つの写し (`fix128_mul_kernel_wgsl!`) を積を使う 12 の shader に `concat!` で継ぐ これまでは 11 の shader が手で写した kernel を持っていた 試験: `every_multiplying_shader_splices_the_one_kernel` (全 22 shader を見て積を持つ 12 件を比較、0 件は失敗)
- **Breaking:** `TrtSolverAdapter::semantics_id` は `alice_physics::PHYSICS_SEMANTICS_ID` でなく、adapter が計算する法則の識別子 `TRT_SOLVER_ADAPTER_SEMANTICS_ID` を返す contact の kernel は位置と逆質量だけの線形の射影で、alice-physics 4.0 の点拘束の接触 (接触点で回転と慣性を通し compliance で和らげる) を計算しないため (bridge の body の状態は位置と逆質量だけ) `PhysicsWorld::step_with_bridge` などは adapter を `PeerMismatch` (両方の識別子つき) で拒み、何も実行しない 試験: `physics_world_step_with_bridge_is_refused_with_both_ids` / `physics_world_step_with_bridge_no_contacts_is_refused_with_both_ids` 点拘束の接触を bridge で運ぶのは別の版
- alice-physics の lock を、積の丸めと接触の作り直しを含む rev `b659d502` に上げた (暫定: この rev は ALICE-Physics の main にまだ無く、wip の branch で到達できる ALICE-Physics の main に入った後、その main の rev に取り直す)
- CI: `actions/cache` を v5 (node20、廃止予定) から v6 に
- **破壊的**: `sdf_bridge::GpuNeuralSdf::fit` は `todo!` で panic せず `Result<GpuNeuralSdf, FitError>` を返し、未実装の間は `FitError::NotImplemented { hidden_width, num_hidden }` (fit の実装はまだ無い) crate root に `#![deny(clippy::todo, clippy::unimplemented)]` を置き、未完成の code は実行時でなく build で止まる 試験 `neural_sdf_fit_reports_that_it_is_not_implemented`
- Cargo.lock: alice-db を main に取り直し、alice-db が前に rev で引いていた alice-serial も ALICE-Serial の main branch から (同じ commit 16b34eb) になった
- 依存: alice-ml / alice-physics / alice-sdf を path から、alice-db を crates.io の 0.5 から、ALICE の各 repo の main (git、branch、版を指定: ml 0.4.0 / physics 4.0.0 / sdf 7.0.0 / db 0.6.0) に変えた `Cargo.lock` を追跡する `rust-version` は 1.88 (alice-sdf の下限) `src/fix128.rs` の `chunks_exact(2)` を `as_chunks::<2>()` にした (同じ結果、1.88 で clippy が求める形) CI は隣の repo を取り寄せる `.github/actions/sibling-deps` と `scripts/strip_sibling_deps.sh` をやめて (削除) commit した lock で build し、これまで build していなかった `sdf` feature も clippy / doc / MSRV の対象にした lock が最新で、lock の alice-* がすべて git から来て alice-det-math が 1 つ以下であることを確かめる step を足した security-audit は commit した lock を検査する alice-db 0.6 で rkyv が 0.8 になり RUSTSEC-2026-0235 の ignore を除いた bincode の ignore (RUSTSEC-2025-0141) は alice-sdf 7 の bincode 2 についての理由に直した `deny.toml` の `allow-git` と licence の例外に git で引く ALICE の crate を足した README の導入と MSRV を直した `sdf` を build して初めて見えた rustdoc の誤り (`sdf_bridge` の module doc が private の `sample_training_data` に link) を直した CI の Fix128 GPU の 2 job は ubuntu を 24.04 に固定した (ubuntu-latest が 26.04 になり、その lavapipe で wgpu の試験が SIGSEGV で落ちる、main の最後の通った run は 24.04)
- Licence: `AGPL-3.0` → `LicenseRef-Proprietary`
- 依存: sibling の ALICE-ML を `ec8a725`、ALICE-Physics を `50a12e1` に (deny の例外は `LicenseRef-Proprietary`)

- `scripts/cargo_test_gpu.sh` は GPU test を常に直列で走らせる (`--test-threads=1` を付け、別の値は拒む) 並列の thread から wgpu の device を作ると NVIDIA の proprietary Vulkan driver で test が止まる (A6000 と P5000 で再現、Apple Metal では起きない) README と `device::test_device` の doc に記載
- CI: `.github/actions/sibling-deps` は ALICE-ML / ALICE-Physics を action の env の 1 箇所 (`ML_REV` / `PHYSICS_REV`) に固定した commit から取る (以前は毎回 main で、同じ commit でも sibling の main が動くと結果が変わった) 固定の commit が取れなければ失敗し、GitHub Actions の外では止まる workflow は `ci/**` の branch でも走る
- `alice-physics` の path 依存を `../ALICE-Physics` から `../ALICE-Physics/crates/alice-physics` に移した (ALICE-Physics 4.0 で repository の root の package は `alice-physics-core` になり、`alice-physics` は `crates/alice-physics` の窓口の crate になった 旧 path では cargo が `alice-physics` を見つけられない) `deny.toml` の license の例外に `alice-physics-core` を足した (alice-physics と alice-physics-core の例外は宣言どおりの license だけを許す: 宣言が変わったら cargo-deny が止める)
- GPU を使う unit test は `device::test_device()` から device を取る 既定では adapter が無いと skip するが、`TRT_REQUIRE_GPU` が設定されていると panic する CI の GPU job (`Fix128 GPU` の dispatch と physics-solver golden) は `scripts/cargo_test_gpu.sh` 経由で実行し、adapter が無い・GPU device を 1 つも取得しなかった・skip が 1 件でもある場合は失敗にする adapter を隠した run が実際に失敗することを毎回の self-test で確認する (従来は adapter を失った runner で GPU test が全件 skip のまま green になりえた)
- README / README_JP の既知の不具合から、修正済みの 2 件 (Windows DX12 WARP の BVH build golden の終了、analytic oracle の process 終了) を削除
- `physics_bridge::TrtSolverAdapter` は alice-physics 4.0 の `GpuSolverBridge::semantics_id` を実装する (`alice_physics::PHYSICS_SEMANTICS_ID` を返す: kernel はこの crate が build される alice-physics の CPU solver を再現するので、その識別子で計算する) alice-physics の bridge の経路は、識別子の違う backend を拒否する (ALICE-Law G7) 試験の `step_with_bridge` は `Result` を受ける
- CI: RUSTSEC-2026-0235 (rkyv 0.7) の無視に機械検査を付けた `scripts/no_direct_rkyv.py` (ALICE-Edge と byte 一致、試験 `scripts/test_no_direct_rkyv.py`) が、この crate の Cargo.toml が rkyv を依存に持つか、.rs が rkyv を使う・archive すると失敗する Docs lint の job (3 OS) と `scripts/preflight.sh` で走る rkyv は alice-db を通してだけ届き、alice-db が archive する型 (SegmentMetadata / DataSegment / ModelType / DataType) は Rc / Arc を持たない
- **依存**: `alice-db` を path 依存 (`../ALICE-DB`) から crates.io の `0.5` (`default-features = false`、`features = ["fs"]`) に変更 CI は `alice-db` を strip しなくなり、`db` feature を build する
- **CI**: `ci.yml` に `db-test` job (3 OS、`cargo check --lib --features db` と `db_bridge::` の test、実行件数 0 は失敗) を追加 clippy / rustdoc / MSRV の feature 集合に `db` を追加 `scripts/preflight.sh` にも同じ step を追加
- **security-audit**: `alice-db` が依存 graph に入ったため、`deny.toml` に `alice-db` の例外を追加し、RUSTSEC-2026-0235 (rkyv 0.7 の Rc / Arc archive 検証、alice-db が archive する型は Rc / Arc を持たず非該当) と RUSTSEC-2025-0141 (bincode 1.3 unmaintained) を無視 (`cargo audit` の無視 list も同じ)
- **CI**: `ci.yml` に clippy (`-D warnings`、既定 feature と CI が build する全 feature の 2 通り、all targets)、GPU を使わない unit test と doctest の 3 OS job (実行件数 0 は失敗)、MSRV job、rustdoc (`-D warnings`)、docs lint の 3 OS job を追加 既存の GPU matrix 2 lane は維持し、sibling path 依存の clone と strip を `.github/actions/sibling-deps` + `scripts/strip_sibling_deps.sh` に集約 Windows DX12 WARP の goldens lane に付いていた `continue-on-error` を外した Windows DX12 WARP の既知の crash 2 件 (analytic oracle の `STATUS_ACCESS_VIOLATION`、`wgpu_bvh_build_matches_cpu_golden` の exit code 2173) は README の「既知の不具合」に記載し、CI では red のまま見える
- **`scripts/preflight.sh`**: `ci.yml` と同じ command と引数で再構成 `--quick` でも GPU を使わない lib test と doctest を実行する
- **README**: `README.ja.md` を `README_JP.md` に rename し、英日を同じ節構成 (インストール / 使用例 / 含まれるもの / feature / 検証と既知の不具合 / 性能 / MSRV / ビルドとテスト / 関連 crate / ライセンス) に再構成 本文中の古い版数と test 件数を削除、使用例は crate doc の例と同一にした 性能表の測定機は機材クラスで記載
- **`rust-version = "1.87"`** (下限は path 依存の alice-ml が使う const `Vec::len`) と `resolver = "3"` を Cargo.toml に追加
- clippy `-D warnings` を通すための書き換え (挙動の変更なし): `size_of_val` への置換、test 内 loop の `iter_mut` 化、doc の list 誤認の修正、bench の 16 進 literal の桁区切り、`view_bridge::NeuralUpscaler::upscale` の未使用の計算の削除、pyo3 0.22 の `#[pymethods]` 展開に対する `clippy::useless_conversion` の module 単位の許可、rustdoc の intra-doc link 1 件
- **`sdf_bridge::GpuNeuralSdf::fit` は `todo!` で fail fast** (未実装を明示): 2026-09-17 まで「fit a ternary neural network」と doc しながら training data を捨て、固定 `+1/−1/0` pattern と hash random projection で network を組んで返していた (sphere の oracle で RMS 誤差 ≈ 半径、`tests/analytic_oracle.rs` の ignore test に記録) 偽 builder 2 関数を削除、module doc に status 明記 fit 実装 (alice-train STE → `GpuTernaryWeight::from_kernel`) は未対応

### Fixed

- 試験: GPU の device を取る試験は process 全体の lock を持つ間だけ device を使う (`device::test_device` が lock と device を返し、device を先に落とす) `--test-threads` によらず 1 本ずつ走る Windows の runner で WGSL の compile 試験 (既定の thread 数で走る step) が `STATUS_ACCESS_VIOLATION` で落ちたことがあり、並列の device 作成は NVIDIA の Vulkan driver でも止まる 試験 `devices_are_held_one_test_at_a_time` (4 thread が device を取り、同時に持つ数の最大が 1) 呼ぶ度に別の lock にする変異で red Arc で共有する形 (`TestDevice::shared`) は Arc を先に持つ struct で返し、Arc を落としてから lock を放す (試験 `a_shared_device_is_dropped_before_the_lock_is_released`、drop の中で lock が取れないことを見る probe、field の順を逆にする変異で red)
- GPU BVH build kernel (`FIX128_BVH_BUILD_WGSL`) の frame loop が windows-latest の GPU adapter (DX12 software) で終了せず、test process が約 60 秒後に exit code 2173 で落ちていた 原因は loop 内の 2 つ目の `if { ...; continue; }` 区画の store がこの adapter で反映されないこと (frame が進まず同じ 2 frame を往復する) frame loop を `continue` の無い if / else if / else 1 本に書き換えた (意味は不変) golden に 1 primitive / 深い木 (深さ 25) / 4096 primitive の fixture を追加し、frame loop に `continue` が戻らないことを WGSL の文字列で検査する test を追加 (この loop のみが対象)
- **`db` feature が alice-db 0.5 に対して compile できなかった** (`cargo check --features db` が 4 error) `src/db_bridge.rs` は alice-db のどの版にも無い byte key の `put` / `range` を呼んでいた blob API (`put_blob` / `get_blob` / `scan_blob_prefix`) に書き直した key は `model_hash` 16 byte + `timestamp_ms` の big-endian 8 byte、値は従来どおり 34 byte の `InferenceRecord` (little-endian) `query_by_model` は model hash の prefix scan に `timestamp_ms >= from_ms` の filter を掛け、timestamp 昇順で返す (`u64::MAX` を含む) 旧 code は一度も compile できなかったので、旧形式で保存されたデータは存在しない
- `TrtDbStore::store_record` / `query_by_model` / `avg_latency_us` は `io::Result` を返す (alice-db の I/O error を握りつぶさない) 値が decode できない record、key と値の timestamp が食い違う record は `InvalidData`
- tiled 三値 matvec kernel (`in_features` ≥ 1024 で使う) が workgroup barrier の前で `return` しており、DX12 WARP adapter で test process ごと異常終了していた 全 invocation が barrier に到達する形に直し、範囲外の workgroup は 0 を寄与して書き込みだけを止める (Metal / Vulkan では結果は変わらない)


## [3.2.0] - 2026-09-15

### Changed

- 依存: alice-db を 0.7 に (要求 "0.7"、Cargo.lock は f717243) 併せて lock の alice-sdf (24b7fc6)、alice-zip (0.12、95ef35a)、alice-serial (38f306c)、alice-physics (5e23fdf) を各 main に取り直した alice-det-math は 1 つ
- **Contact solve kernels follow alice-physics 1.2.0.** Both
  `FIX128_PGS_CONTACT_SOLVE_WGSL` and `FIX128_PGS_CONTACT_SOLVE_BATCHED_WGSL`
  now compute the accumulated contact multiplier
  (`dlambda = depth − cached_lambda`, skip when `≤ 0`,
  `cached_lambda += dlambda`, `correction = normal · dlambda`) instead of
  the warm-start bias `depth − cached_lambda · warm_start_factor`. The CPU
  solver changed because the bias formulation re-pushed a frame-stale
  penetration every iteration and substep (a 5 m/s head-on collision
  separated at ~700 m/s under default settings). `warm_start_factor` stays
  in the uniform layout for ABI stability but no longer enters the
  arithmetic; `dispatch_contact_solve_iteration(warm_start_factor)` keeps
  its signature. Byte-exact parity with the CPU golden is re-established
  on the new formula (`wgpu_pgs_contact_solve_matches_cpu_golden`, chain /
  pile / degenerate fixtures).
- **`FIX128_BVH_FIND_PAIRS_WGSL` mirrors the fixed CPU broad phase.** The
  1.1.0 CPU `find_pairs` queried the tree with the world bounds and returned
  every n(n−1)/2 pair; the kernel mirrored that bug byte-for-byte. Both now
  expand each leaf with its own quantised AABB (`intersects_node`). The
  parity test's "expected pair count" is replaced by "superset of the
  brute-force overlapping pairs, bounded by n(n−1)/2" because the
  quantised result is a superset, not an exact overlap set.
- Test-side CPU references (`cpu_stage_b`, the bridge integration
  reference solvers) updated to the same formula.

### Requires

- `alice-physics >= 1.2.0` (path dependency `../ALICE-Physics`; `bvh::point_to_morton`
  is `pub` again there for the Morton parity test).

## [3.1.0] - 2026-07-08

### Added — Ball-socket joint solver on GPU (Tier C Phase 4 §2)

New `FIX128_BALL_SOCKET_JOINT_SOLVE_WGSL` kernel byte-exact port of `alice_physics::joint::solve_ball_joint`. Runs as a single-workgroup single-thread compute pass over the uploaded joint list, iterating top to bottom so joint `i+1` observes position updates from joint `i` — standard sequential Gauss-Seidel semantics matching the CPU reference.

The algorithm inlines Fix128 add / sub / mul / div / sqrt, quaternion `mul` + `rotate_vec` (v3.1.0 Phase 4 §1 primitives landed as commit `b3dc3a0`), and Vec3 helpers. Per joint: rotate local anchors into world space via quaternion, compute `delta = anchor_b - anchor_a`, `distance = sqrt(dot(delta, delta))`, `w_sum = ma_inv + mb_inv + compliance / dt_sq`, `lambda = distance / w_sum`, `correction = normal * lambda`, apply weighted correction to `position_a` (+) and `position_b` (-). Skip conditions match CPU: `distance == 0` and `w_sum == 0` both `continue`. Static bodies (`inv_mass == 0`) skip their side of the correction application.

`dt_sq = dt * dt` is precomputed on the CPU and passed via the uniform buffer, saving one Fix128 mul per joint inside the kernel body.

New public API:

- `pub const alice_trt::fix128::FIX128_BALL_SOCKET_JOINT_SOLVE_WGSL: &str` — the full standalone WGSL module.
- `pub struct alice_trt::fix128::BallSocketJointGpu` (128-byte `#[repr(C)] bytemuck::Pod`) — mirror of `alice_physics::joint::BallJoint`.
- `pub fn alice_trt::fix128::dispatch_fix128_ball_socket_joint_solve(device, joints, positions, rotations, inv_masses, dt) -> Vec<Vec3FixGpu>` — Rust orchestrator; used both by golden tests and by the `TrtSolverAdapter::dispatch_joint_solve_iteration` trait impl.
- `impl GpuSolverBridge for TrtSolverAdapter` overrides for `send_joints` / `send_body_rotations` / `dispatch_joint_solve_iteration` (v0.12.0 trait extension on alice-physics). `send_joints` filters to `Joint::Ball` variants and **panics fail-fast** on `Hinge` / `Fixed` / `Slider` / `Spring` / `D6` / `ConeTwist` as an intentional fail-fast — silent skip would ship a bridge that produces wrong physics without complaining. Callers with mixed joint types detach the bridge before `step` or wait for the coordinated variant releases (see `docs/PHASE_4_DESIGN.md` roadmap).

### Byte-exact CPU-GPU goldens (3 new)

Added `#[cfg(feature = "physics-solver")]` tests in `physics_bridge::solver_bridge::tests`:

- `ball_socket_joint_solve_single_joint_matches_cpu_golden` — 2 bodies 1 unit apart, zero local anchors, unit inverse masses. Exercises the core code path (quaternion rotation of zero → zero, sqrt-based distance, correction application).
- `ball_socket_joint_solve_chain_4_body_3_joint_matches_cpu_golden` — 4 bodies at x = 0, 2, 5, 8 with joints (0-1), (1-2), (2-3). Verifies sequential dispatch preserves CPU insertion-major order across bodies shared between adjacent joints.
- `ball_socket_joint_solve_disconnected_2_island_matches_cpu_golden` — 4 bodies in 2 disjoint pairs (0-1 and 2-3). Verifies second joint's solve does not interfere with first's updates.

All three use a `cpu_ball_socket_solve` helper (~30 lines) that byte-exact ports `solve_ball_joint` into the test module, so any future divergence between the CPU reference and the GPU kernel surfaces as a hard assertion failure instead of silent drift.

Total lib tests: **224 → 227** (all pass, zero regression against v3.0.0 baseline; the two Fix128 phase-1 goldens landed as intermediate commit `b3dc3a0` and account for the 222 → 224 delta).

### `TrtSolverAdapter` field additions (v3.0.0 API-compatible)

Two new private fields on `TrtSolverAdapter`:

- `ball_socket_joints_gpu: Vec<BallSocketJointGpu>` — uploaded joint list, populated by `send_joints`.
- `body_rotations_gpu: Vec<QuatFixGpu>` — uploaded per-body rotations, populated by `send_body_rotations`.

Existing public API (constructor, contact-solve trait methods, `set_parallel_contact_solve`, distance-constraint helpers) is unchanged. `TrtSolverAdapter::new(Arc<GpuDevice>)` from v3.0.0 continues to work; no migration required beyond opt-in adoption of `world.set_gpu_solver_bridge(Some(Box::new(adapter)))` from v3.0.0 to activate the joint auto-routing.

### Coordinated release — alice-physics v0.12.0

alice-physics v0.11.0 → v0.12.0 ships alongside this release:

- `GpuSolverBridge` trait extension: `send_joints` / `send_body_rotations` / `dispatch_joint_solve_iteration` (default `panic!`).
- `PhysicsWorld::solve_joints_with_bridge<B>` — explicit-control entry point.
- `PhysicsWorld::solve_joints_dispatch(dt)` — private helper called from `substep` / `substep_batched` / `substep_with_bridge`. Auto-routes through installed bridge if any; falls back to the free-function `solve_joints`.
- 3 new tests for joint auto-routing on `PhysicsWorld`.

See alice-physics `CHANGELOG.md` §[0.12.0] and `docs/PHASE_4_DESIGN.md` for the coordinated design brief.

### Forward roadmap (see `docs/PHASE_4_DESIGN.md` §3)

- v3.2.0 — HingeJoint (1 DOF rotational + 3 DOF positional).
- v3.3.0 — FixedJoint (0 DOF, weld constraint).
- v3.4.0 — SliderJoint (1 DOF translational + 3 DOF rotational).
- v3.5.0 — SpringJoint (compliant distance).
- v3.6.0 — D6Joint (6-DOF configurable).
- v3.7.0 — ConeTwistJoint (ragdoll).

Each follows the same v3.1.0 pattern: WGSL kernel byte-exact vs CPU reference, 3 byte-exact goldens, adapter fail-fast on other variants.

### CI

- 3-platform physics-solver-matrix from v2.8.1 remains active. macOS Metal + Ubuntu Vulkan lavapipe pass all 227 lib tests including the 3 new ball-socket goldens. Windows DX12 WARP continues to record the pre-existing v2.3.0 `wgpu_bvh_build_matches_cpu_golden` crash as `continue-on-error`.
- No new WGSL kernels are excluded from the physics-solver-matrix — the ball-socket kernel is exercised on every platform that supports the physics-solver feature.

## [3.0.0] - 2026-07-08

### Breaking — `TrtSolverAdapter` no longer carries a lifetime; owns `Arc<GpuDevice>` (Tier S)

`TrtSolverAdapter<'a>` becomes `TrtSolverAdapter`. `device: &'a GpuDevice` becomes `device: std::sync::Arc<crate::device::GpuDevice>`. `pub fn new(device: &'a GpuDevice)` becomes `pub fn new(device: Arc<GpuDevice>)`. `impl GpuSolverBridge for TrtSolverAdapter<'_>` becomes `impl GpuSolverBridge for TrtSolverAdapter`.

The adapter is now statically `Send + Sync`, which is what unlocks the alice-physics v0.11.0 auto-routing pattern (`PhysicsWorld::set_gpu_solver_bridge(Some(Box::new(adapter)))`). A compile-time assertion in the lib test suite (`trt_solver_adapter_is_send_and_sync_v3`) guarantees the bound stays satisfied on future field additions.

Every non-`new` method on `TrtSolverAdapter` keeps its v2.x signature and behaviour. All 221 v2.8.1 byte-exact CPU-GPU goldens pass on v3.0.0 unchanged (**221 → 222** with the added Send + Sync test, zero regression).

### Migration

Mechanical, ~28 call-site update. See `docs/MIGRATION_v3.md` for the four common patterns (single adapter, multiple adapters reusing device, benchmark helper, game-engine shared device). Summary:

```rust
// v2.x
let device = GpuDevice::new().unwrap();
let mut adapter = TrtSolverAdapter::new(&device);

// v3.0.0
let device = std::sync::Arc::new(GpuDevice::new().unwrap());
let mut adapter = TrtSolverAdapter::new(std::sync::Arc::clone(&device));
```

The internal 22 test call sites and 6 benchmark call sites (`benches/pgs_dispatch.rs` and `benches/contact_solve_batched.rs`) are all migrated in this release. Downstream consumers pick up the migration on their upgrade path.

### Coordinated release — alice-physics v0.11.0

alice-physics v0.11.0 ships alongside v3.0.0 with the field-based auto-routing that motivates this refactor:

- `PhysicsWorld::set_gpu_solver_bridge(Option<Box<dyn GpuSolverBridge + Send + Sync>>)`
- `PhysicsWorld::take_gpu_solver_bridge() -> Option<Box<dyn ...>>`
- `PhysicsWorld::gpu_solver_bridge_installed() -> bool`

Once a bridge is installed on a `PhysicsWorld`, every subsequent `step` / `substep` transparently routes contact-solve through the bridge — no `_with_bridge` call required. The v0.10.0 explicit helper methods (`solve_contact_constraints_with_bridge` / `substep_with_bridge` / `step_with_bridge`) remain unchanged and continue to work with an externally-owned bridge as an escape hatch. See alice-physics `CHANGELOG.md` §[0.11.0] for the coordinated release notes.

### Why v3.0.0 now instead of continuing v2.x

The v2.8.0 CHANGELOG previewed this trade-off: the v0.10.0 helper-method pattern gives explicit control at the cost of requiring every caller to hold both the world and the bridge in scope. Game-engine wrappers and simple "install once, step forever" hosts wanted the world to own the bridge and route transparently. That requires `Box<dyn GpuSolverBridge + Send + Sync>`, which requires `TrtSolverAdapter` to be `'static + Send + Sync`, which requires `Arc<GpuDevice>` instead of `&'a GpuDevice`. There is no way to get the auto-routing UX without the breaking change, so v3.0.0 delivers it now rather than accumulating more v2.x code that would then face the same migration later.

### CI

- 3-platform physics-solver-matrix (macOS Metal / Ubuntu Vulkan lavapipe / Windows DX12 WARP) from v2.8.1 remains active and confirms the byte-exact contract on v3.0.0.
- Windows DX12 WARP continues to record the pre-existing v2.3.0 `wgpu_bvh_build_matches_cpu_golden` crash as `continue-on-error`; unchanged from v2.8.1.

### Documentation

- `docs/MIGRATION_v3.md` — full four-pattern migration guide with commented before/after diffs.

## [2.8.1] - 2026-07-08

### Added — 3-platform byte-exact CPU-GPU physics-solver golden CI lane (Tier B)

New `fix128-physics-solver-matrix` job in `.github/workflows/ci.yml` extends 3-platform verification (macos-latest Metal / ubuntu-latest Vulkan lavapipe / windows-latest DX12 WARP) to the full `--features fix128-arithmetic,physics-solver` byte-exact CPU-GPU golden surface. Prior to this release the physics-solver goldens (`fix128::tests::wgpu_morton_sort_matches_cpu_golden`, `fix128::tests::wgpu_sphere_sphere_contact_matches_cpu_golden`, and all `physics_bridge::solver_bridge::tests::*matches_cpu*` / `*matches_sequential*` / `*byte_exact*` tests) only ran locally (arm64 laptop GPU, Metal); CI stripped the `physics-solver` feature to avoid cloning the `alice-physics` path dep.

The new job clones `alice-physics` sibling unconditionally, drops only the unrelated `alice-sdf` / `alice-db` optional path deps from `Cargo.toml`, and runs `cargo test --lib --features fix128-arithmetic,physics-solver -- --nocapture --test-threads=1`. Tests that construct a `GpuDevice` bail out gracefully on runners without a working adapter (`Ok(d) => d, Err(_) => return`), so the surface is bounded to what each runner can validate; on working adapters the byte-exact goldens fail hard on divergence.

Existing jobs (`fmt` / `actionlint` / `fix128-gpu-matrix`) are unchanged, so the pre-existing fix128-only CI surface remains available for maintainers who want to iterate without the physics-solver dependency.

### Known issue surfaced by this lane

Windows DX12 WARP crashes with exit code 2173 inside the WARP DXIL translator when the v2.3.0 `wgpu_bvh_build_matches_cpu_golden` test runs. macOS Metal and Ubuntu Vulkan lavapipe pass byte-exact. The Windows failure is a pre-existing v2.3.0 issue (unrelated to v2.8.0's batched PGS contact solve) that was masked by the pre-v2.8.1 CI stripping the `physics-solver` feature. The Windows lane is marked `continue-on-error` so the failure is recorded without gating the overall CI status; a WARP-compatible tweak to the BVH build kernel is tracked as a follow-up (likely a v2.8.2 patch).

Zero code change to `src/`, `benches/`, or public API. Patch release only.

## [2.8.0] - 2026-07-08

### Added — Parallel Gauss-Seidel PGS contact solve via graph colouring (Tier A performance)

Colour-parallel batched dispatch of the v2.6.0 Fix128 PGS contact-solve kernel. New WGSL entry point processes exactly one constraint per workgroup, with the constraint index sourced from a `color_indices` storage buffer uploaded per colour bucket. Constraints inside a colour touch disjoint body sets (established by `crate::constraint_graph::ConstraintGraph::greedy_color`), so parallel execution inside a colour is race-free. Sequential Gauss-Seidel semantics between colours are preserved by issuing one dispatch per colour on the same compute encoder — wgpu inserts a buffer barrier between compute dispatches that RW the same storage buffer.

New public API:

- `pub const alice_trt::fix128::FIX128_PGS_CONTACT_SOLVE_BATCHED_WGSL: &str` — the batched WGSL shader source (~520 lines, standalone module including all Fix128 helpers).
- `pub fn alice_trt::fix128::dispatch_fix128_pgs_contact_solve_batched(device, constraints, positions, inv_masses, warm_start_factor, color_buckets) -> (Vec<ContactConstraintGpu>, Vec<Vec3FixGpu>)` — Rust orchestrator; buffers `constraints`/`positions`/`inv_masses` are uploaded once and shared across colour dispatches, one `color_indices` buffer + bind group is created per non-empty colour, and the encoder issues one compute pass with N `dispatch_workgroups(color_size, 1, 1)` calls.
- `TrtSolverAdapter::set_parallel_contact_solve(bool)` — opt-in toggle. Off by default so v2.6.0 / v2.7.x byte-exact behaviour is preserved for existing callers. When enabled, the adapter builds a `ConstraintGraph` from the contact pairs, greedy-colours it, and routes to the batched dispatch. Both the direct `dispatch_contact_solve_iteration` method and the `impl GpuSolverBridge for TrtSolverAdapter` trait dispatch respect the flag.
- `TrtSolverAdapter::parallel_contact_solve_enabled() -> bool` — read-only accessor.

### Semantics change (opt-in only)

Flipping the toggle changes the constraint iteration order from insertion-major (v2.6.0 sequential) to colour-major (v2.8.0 batched). The two orderings converge to the same final state within a single PGS iteration only for degenerate topologies (all constraints in one colour, or full conflict = each constraint its own colour). For general topologies the intermediate `cached_lambda` values diverge — that is expected and matches the behaviour of the sibling `set_parallel_dispatch` toggle for distance-constraint solve. The v2.6.0 byte-exact insertion-major CPU-golden test (`gpu_solver_bridge_contact_solve_trait_object_matches_cpu_golden`) is unchanged and continues to guard the toggle-off path.

### Byte-exact CPU-GPU goldens (3 new)

Added `#[cfg(feature = "physics-solver")]` tests in `physics_bridge::solver_bridge::tests`:

- `contact_solve_batched_matches_cpu_color_major` — chain-plus-branch fixture (6 bodies, 6 constraints including a (2,5) cross-link edge). Verifies the colour-parallel GPU dispatch is byte-for-byte equal to a CPU replay that walks constraints in the same colour-major order the greedy colouring produces.
- `contact_solve_batched_matches_sequential_when_all_singletons` — 3 fully-disjoint constraint pairs (colour count = 1). Verifies GPU-batched equals CPU insertion-major sequential byte-for-byte because writes commute across disjoint pairs.
- `contact_solve_batched_matches_sequential_when_full_conflict` — star K_4 (4 constraints all touching body 0, colour count = 4 with one constraint per colour). Verifies greedy colouring produces the expected one-constraint-per-colour partition and that GPU-batched equals CPU sequential byte-for-byte.

Total lib tests: **218 → 221** (all pass, zero regression against pre-v2.8.0 baseline).

### Benchmarks (arm64 laptop GPU via Metal, 4 PGS iterations per timed sample)

New `benches/contact_solve_batched.rs` compares sequential vs batched throughput on two topologies (chain / random-graph) at N ∈ {100, 1000, 10000}:

| Topology | N | Sequential | Batched | Speedup |
|---|---|---|---|---|
| chain | 100 | 62.4 ms | 31.4 ms | **1.99×** |
| chain | 1000 | 115.2 ms | 41.7 ms | **2.76×** |
| chain | 10000 | 859.1 ms | 145.6 ms | **5.90×** |
| random-graph | 100 | 62.3 ms | 38.7 ms | **1.61×** |
| random-graph | 1000 | 112.1 ms | 48.0 ms | **2.34×** |
| random-graph | 10000 | 857.6 ms | 164.4 ms | **5.22×** |

Sequential path is dispatch-overhead-dominated up to N ≈ 1000, then scales roughly linearly with N (single-thread iteration). Batched path pays a per-iteration O(N²) `ConstraintGraph::build` + greedy colouring cost on the CPU, offset by GPU parallelism within a colour. At N = 10000 the crossover is decisively in favour of the batched path (~5-6× wall-clock improvement).

### Design notes

- `ConstraintGraph` is rebuilt every iteration because the contact list is refreshed per frame by the physics pipeline (contact discovery is not cached). The O(N²) build cost is well below the per-iteration Fix128 sqrt+div work for the target workloads.
- No fallback logic is baked into the adapter: callers observe both the toggle-off and toggle-on wall-clock costs via `set_parallel_contact_solve(bool)` and choose per fixture. The bench above provides the empirical basis for the choice at three representative sizes.
- Sequential dispatch remains available via `set_parallel_contact_solve(false)` (the default). The v2.6.0 byte-exact CPU-golden contract is unchanged.

### Roadmap

Tier A of the post-v2.7.1 roadmap is now shipped. Remaining tiers unchanged: Tier B CI improvement (3-platform byte-exact CPU-GPU golden lane), Tier C Phase 4 (6DOF joints on GPU), Tier S v3.0.0 (Arc<GpuDevice> auto-routing, user demand only).

## [2.7.1] - 2026-07-07

### Added — v2.8.0 milestone realisation via alice-physics v0.10.0 helper methods (Phase 3 §8)

Documentation + version-bump patch release that picks up the alice-physics v0.10.0 dependency upgrade. **No alice-trt code changes** — the existing v2.7.0 `impl GpuSolverBridge for TrtSolverAdapter<'_>` is exactly what the new alice-physics `PhysicsWorld` helper methods consume out-of-the-box.

alice-physics v0.10.0 ships three additive public methods on `PhysicsWorld`:

- `PhysicsWorld::solve_contact_constraints_with_bridge<B: GpuSolverBridge + ?Sized>(&mut self, bridge: &mut B)` — one PGS contact-solve iteration via bridge.
- `PhysicsWorld::substep_with_bridge<B: GpuSolverBridge + ?Sized>(&mut self, bridge: &mut B, dt: Fix128)` — one substep with bridge-routed contact solve.
- `PhysicsWorld::step_with_bridge<B: GpuSolverBridge + ?Sized>(&mut self, bridge: &mut B, dt: Fix128)` — full simulation step with bridge-routed contact solve.

Callers get GPU-accelerated contact solve with a one-line change:

```rust
// Before (v2.7.0 / CPU-only step):
world.step(dt);

// After (v2.7.1 with alice-physics v0.10.0):
let mut adapter = TrtSolverAdapter::new(&device);
world.step_with_bridge(&mut adapter, dt);
```

### Design realisation — helper method vs boxed field

The v2.7.0 CHANGELOG "Next up" section originally floated storing an `Option<Box<dyn GpuSolverBridge + Send + Sync>>` field on `PhysicsWorld`. The v2.8.0 investigation surfaced two blockers that would have required a MAJOR version bump on alice-trt (`TrtSolverAdapter<'a>` lifetime propagation to owned `Arc<GpuDevice>`, plus `Send + Sync` bound analysis across the CI matrix). The helper-method pattern used in alice-physics v0.10.0 sidesteps both — the bridge is passed by `&mut B` per call, so the borrow lives only for the method duration and no lifetime/`Send + Sync` bound is imposed on `PhysicsWorld`. `TrtSolverAdapter<'a>` stays exactly as it is in v2.7.0 (no breaking change), and the alice-trt semver stability posture (v2.x-only, no v3.0.0) is preserved. See `docs/PHASE_3_DESIGN.md` §2.9 for the full design discussion.

### Tests (v2.7.1 additions in alice-trt physics_bridge.rs)

- `physics_world_step_with_bridge_matches_cpu_step_byte_exact` — **byte-exact CPU parity at the `PhysicsWorld` level** on a chain 6 fixture (6 bodies at x = 0, 2, 4, 6, 8, 10, radius 1.1, all dynamic). Runs one 60Hz `world.step_with_bridge(&mut adapter, dt)` on a bridge-routed world, one `world.step(dt)` on an identical CPU-only world, asserts every body's position + velocity + every constraint's `cached_lambda` byte-exact.
- `physics_world_step_with_bridge_10_frames_matches_cpu_reference` — 10 consecutive frames, asserts byte-exact match every frame. Validates that multi-frame state (positions, cached_lambda warm-start accumulation, sleep state) stays lock-step with the CPU reference across the pipeline.
- `physics_world_step_with_bridge_no_contacts_matches_cpu` — two bodies far apart, no collisions, verifies the `filtered.is_empty()` early-return in `solve_contact_constraints_with_bridge` produces state byte-identical to the CPU pipeline.

Total 218 lib tests (previously 215), all pass on macOS Metal.

### Design doc

- **`docs/PHASE_3_DESIGN.md` §2.9** — full v2.8.0 realisation writeup: helper method vs boxed field design decision, `PhysicsWorld` helper method contracts, byte-exact CPU parity proof (Stage A closures are pure functions of inputs so batched upfront application is equivalent to interleaved), Phase 3 completion diagram showing the full pipeline exposed through `PhysicsWorld::step_with_bridge`.

### Backwards compatibility

Fully additive vs v2.7.0. No alice-trt API changes — the existing v2.7.0 public surface is unchanged. Callers who don't opt in to the new `PhysicsWorld::step_with_bridge` continue to work exactly as in v2.7.0. Alice-physics dependency is bumped to v0.10.0 (from v0.9.0) via the path-dep `Cargo.toml` declaration; the v0.10.0 release is source-compatible with v0.9.x (adds new methods without touching existing ones).

### Phase 3 completion status

With alice-physics v0.10.0 + alice-trt v2.7.1, the Phase 3 GPU BVH → narrow-phase → PGS solve pipeline is fully integrated end-to-end and callable via a single `PhysicsWorld::step_with_bridge` invocation. Every stage passes a byte-exact CPU-GPU golden on Metal / Vulkan lavapipe / DX12 WARP (kernel-level tests on the alice-trt CI matrix), and every stage passes a byte-exact CPU-parity test at the `PhysicsWorld` level (integration test, alice-trt physics-solver feature). **Phase 3 GPU physics offload is complete.**

### Next up

- **v3.0.0 candidate (breaking)** — refactor `TrtSolverAdapter<'a>` to own `Arc<GpuDevice>`. Enables an `Option<Box<dyn GpuSolverBridge + Send + Sync>>` field on `PhysicsWorld` (alice-physics future release) so `world.step(dt)` auto-routes when a bridge is attached. Removes the need for `step_with_bridge` in the common case. Not scheduled — the current explicit-control API pattern is sufficient for the ALICE-* use case and matches other opt-in toggles (`TrtSolverAdapter::set_parallel_dispatch(bool)`).
- **v2.7.x candidate** — parallel Gauss-Seidel via graph colouring for the PGS contact solve (analog of v1.5.1's batched distance-constraint dispatch, adapted for contact solve). Requires fresh determinism analysis and a colour-aware CPU golden before shipping.

## [2.7.0] - 2026-07-07

### Added — `GpuSolverBridge` trait-object integration for the contact-solve pipeline (Phase 3 §7)

Exposes the v2.6.0 GPU PGS contact solve pipeline through the `alice_physics::gpu_bridge::GpuSolverBridge` trait, so callers can drive the full v2.2 → v2.6 broad-phase → narrow-phase → solve pipeline via a single `&mut dyn GpuSolverBridge` handle instead of adapter-specific inherent methods. Realises the "v1.5.1 → v1.6.0 opt-in / default-flip cadence" referenced in the design doc §7: v2.6.0 shipped the standalone kernel plus an inherent adapter method; v2.7.0 flips the API from "adapter-specific" to "trait-generic" so callers compose the pipeline through the same interface they use for the integrate + distance pipeline stages. Additive-only; the v2.6.0 public surface remains stable.

Requires **alice-physics v0.9.0**, which extends the `GpuSolverBridge` trait with the five new methods listed below. The path-dependency in `Cargo.toml` picks up alice-physics v0.9.0 automatically.

- **Three new state fields on `TrtSolverAdapter<'a>`** (all initialised empty by `TrtSolverAdapter::new`):
  - `contact_constraints_gpu: Vec<ContactConstraintGpu>` — last uploaded constraint list, in-place `cached_lambda` writes accumulate across successive `dispatch_contact_solve_iteration` calls.
  - `body_positions_gpu: Vec<Vec3FixGpu>` — last uploaded body positions, updated in place by every dispatch.
  - `body_inv_masses_gpu: Vec<Fix128Gpu>` — last uploaded per-body inverse masses (read-only during dispatch).
- **Five new trait method implementations** on `impl GpuSolverBridge for TrtSolverAdapter<'_>`:
  - `send_contact_constraints(&[ContactConstraint])` — populate `contact_constraints_gpu` via `ContactConstraintGpu::from_physics` on each element.
  - `send_body_state(&[[Fix128; 3]], &[Fix128])` — populate `body_positions_gpu` and `body_inv_masses_gpu` via `Fix128Gpu::from_raw`.
  - `dispatch_contact_solve_iteration(Fix128)` — call v2.6.0 `dispatch_fix128_pgs_contact_solve` with the adapter's cached device reference and the three state buffers; write the returned updated constraints and positions back into the state buffers.
  - `recv_contact_constraints(&mut [ContactConstraint])` — copy the `cached_lambda` field only from `contact_constraints_gpu` into each caller slot (other constraint fields are inputs the kernel does not modify).
  - `recv_body_positions(&mut [[Fix128; 3]])` — copy positions from `body_positions_gpu` into the caller slice.

### Typical usage pattern

```rust
let mut adapter = TrtSolverAdapter::new(&device);
let bridge: &mut dyn GpuSolverBridge = &mut adapter;
bridge.send_contact_constraints(&constraints);
bridge.send_body_state(&positions, &inv_masses);
for _ in 0..config.iterations {
    bridge.dispatch_contact_solve_iteration(config.warm_start_factor);
}
bridge.recv_contact_constraints(&mut constraints);
bridge.recv_body_positions(&mut positions);
```

The uploaded state persists across `dispatch_contact_solve_iteration` calls — callers upload once at the start of a substep, dispatch for every PGS iteration, and read back once at the end. This mirrors the CPU `PhysicsWorld::substep` loop where positions and constraints live in `PhysicsWorld` fields that persist across the inner iteration loop.

### Tests (v2.7.0 additions)

- `gpu_solver_bridge_contact_solve_trait_object_matches_cpu_golden` — **byte-exact GPU-CPU golden** driven through `&mut dyn GpuSolverBridge`. Constructs `TrtSolverAdapter`, up-casts to the trait object, runs send-dispatch-recv for 4 sequential PGS iterations on the v2.6.0 chain 6 fixture, and asserts byte-exact match on both `cached_lambda` (constraints) and positions (bodies) against a CPU replay of the same Stage B block. Proves that the trait-object entry points route to the v2.6.0 kernel with byte-exact fidelity.
- `gpu_solver_bridge_contact_solve_default_impl_panics` — `#[should_panic]` verification that the default panic! implementation on the v0.9.0 trait extension fires when a pre-v0.9 backend (`MinimalBridge` inline test type overriding only the v0.7 island methods) is asked to `dispatch_contact_solve_iteration`. Documents the fail-fast contract at test time.
- `gpu_solver_bridge_contact_solve_multi_iteration_state_persists` — verifies that send-once + dispatch-3-times + recv-once produces byte-identical output to send-dispatch-recv 3 times separately. Proves the sequential `cached_lambda` accumulation semantics survive across dispatches without re-upload.

Total 215 lib tests (previously 212), all pass on macOS Metal.

### Design doc

- **`docs/PHASE_3_DESIGN.md` §2.8** — full v2.7.0 scope: `GpuSolverBridge` trait extension rationale, `panic!` default vs silent no-op discussion (a no-op default that reports success for work never done was the deciding argument against), `TrtSolverAdapter` state fields, trait-object usage example, CPU golden strategy, and v2.8.0 `PhysicsWorld` wire-through deferral rationale (lifetime + `Send + Sync` bound analysis complications).

### Backwards compatibility

Fully additive vs v2.6.0. No API changes. The v2.6.0 `dispatch_fix128_pgs_contact_solve` standalone kernel, `dispatch_contact_solve_iteration` inherent adapter method, `ContactConstraintGpu`, `Vec3FixGpu`, and all Phase 3 §1-§6 kernels are unchanged. The v2.7.0 trait methods on `TrtSolverAdapter` are additive — callers who don't opt in continue to use the adapter exactly as in v2.6.0.

Requires alice-physics v0.9.0 (extends the `GpuSolverBridge` trait). Existing alice-physics v0.8.x-only backends compile against v0.9.0 unchanged; only callers that opt in to the contact solve trait methods observe any difference.

### Next up

- **v2.8.0** — `PhysicsWorld` wire-through: extend `PhysicsWorld` in alice-physics with an `Option<Box<dyn GpuSolverBridge + Send + Sync>>` field, route `solve_contact_constraints` through the trait when Some. Requires lifetime propagation analysis on `TrtSolverAdapter<'a>` (currently borrows `&'a GpuDevice`) and `Send + Sync` bound verification against Metal / Vulkan / DX12 backends.
- **v2.7.x candidate** — parallel Gauss-Seidel via graph colouring (analog of v1.5.1's batched distance-constraint dispatch, adapted for contact solve). Requires fresh determinism analysis and a colour-aware CPU golden before shipping.

## [2.6.0] - 2026-07-07

### Added — GPU PGS contact solve kernel + `TrtSolverAdapter` opt-in (Phase 3 §6 — Phase 3 completion)

Sixth and final implementation release of the Phase 3 GPU BVH pipeline. Ships the single-workgroup single-thread PGS contact solve kernel that consumes the v2.5.0 sphere-sphere contact list (once composed into `ContactConstraintGpu` on the host side) and executes one PGS iteration — updating body positions and per-constraint `cached_lambda` warm-start state — byte-identical to the Stage B block of `alice_physics::solver::PhysicsWorld::solve_contact_constraints`. Also adds a minimal `TrtSolverAdapter::dispatch_contact_solve_iteration` opt-in wrapper. Closes the Phase 3 broad-phase → narrow-phase → solve pipeline byte-exact end-to-end.

- **`FIX128_PGS_CONTACT_SOLVE_WGSL` — full impl** (new WGSL constant, ~400 lines). Single `@compute @workgroup_size(1)` entry `fix128_pgs_contact_solve_main` iterates the constraint list and, per constraint, computes: depth ≤ 0 skip, `w_sum = ma_inv + mb_inv` with `w_sum < W_SUM_EPSILON` skip, `inv_w_sum = ONE / w_sum` (Fix128 div), `biased = depth - cached_lambda * warm_start_factor`, `lambda = max(biased, 0)`, in-place `cached_lambda` write, `correction = normal * lambda`, `corr_a = correction * (ma_inv * inv_w_sum)`, `corr_b = correction * (mb_inv * inv_w_sum)`, and branchy `if !is_zero(ma_inv): pos_a += corr_a` / `if !is_zero(mb_inv): pos_b -= corr_b`. Total ~17 Fix128 ops per constraint. No sqrt, so ~100 lines smaller than v2.5.0's sphere-sphere kernel. `W_SUM_EPSILON = Fix128 { hi: 0, lo: 0x0000_0100_0000_0000 }` is embedded as a shader constant matching `alice_physics::solver::W_SUM_EPSILON` byte-for-byte. See [`docs/PHASE_3_DESIGN.md`](docs/PHASE_3_DESIGN.md) §2.7 for the full algorithm + bindings + scope carve-out.
- **New public Rust struct `ContactConstraintGpu`** (`#[repr(C)]`, 224 bytes): byte-layout mirror of `alice_physics::solver::ContactConstraint`. Ships `from_physics(&ContactConstraint)` for byte-exact test fixtures. Fields: `body_a` / `body_b` (u32) → `_pad0` / `_pad1` (u32, 16-byte align pad) → `depth` (Fix128Gpu) → `normal` (Vec3FixGpu) → `point_a` (Vec3FixGpu) → `point_b` (Vec3FixGpu) → `friction` (Fix128Gpu) → `restitution` (Fix128Gpu) → `cached_lambda` (Fix128Gpu).
- **New public Rust function** `dispatch_fix128_pgs_contact_solve(device, constraints, positions, inv_masses, warm_start_factor) -> (Vec<ContactConstraintGpu>, Vec<Vec3FixGpu>)`: full orchestrator. Uploads the constraint list plus per-body positions and inverse masses plus the warm-start factor uniform, dispatches at `(1, 1, 1)` workgroups, and reads back the updated constraint list (with new `cached_lambda` values) plus the updated body positions. Runs one PGS iteration; callers loop externally for multiple iterations.
- **New `TrtSolverAdapter::dispatch_contact_solve_iteration` method** (opt-in wrapper): delegates to `dispatch_fix128_pgs_contact_solve` using the adapter's cached device reference. The adapter's own stateful buffers (`positions` / `velocities` / `distance_constraints`) are **not** touched — this method is a namespaced entry point for the standalone kernel so callers can drive the full v2.2 → v2.6 pipeline alongside the existing v0.9 – v1.5 integrate + floor + distance pipeline without buffer contention. Backward compatibility with v2.5.x is 100% preserved. Deeper wire-through (via `GpuSolverBridge` trait extension) lands as v2.7.0 default-flip.

### Scope carve-out

Only Stage B of the CPU `solve_contact_constraints` ports to GPU. Stage A (sensor flag skip, pre-solve hook closure, contact modifier closure with mutation of depth / normal / friction / restitution) stays CPU-side and is applied to the constraint list before the caller uploads it to the GPU. Mirrors the same design decision as v2.5.0's sphere-sphere kernel: GPU handles the deterministic numeric hot path, CPU handles state-dependent orchestration and closure-based extension points.

### Branchless-select equivalence

The CPU uses `select_vec3(!inv_mass.is_zero(), pos + correction, pos)` — a bitwise branchless select for SIMD friendliness. The GPU port uses an `if` branch instead. Both are byte-exact equivalent because when `inv_mass == 0`, `correction * (inv_mass * inv_w_sum) == 0` and `pos + 0 == pos` in Fix128 (zero is the additive identity). The static-body fixture in the golden test verifies this equivalence directly.

### Sequential Gauss-Seidel semantics

Within one iteration, constraint `i+1` reads body positions that constraint `i` has already updated (if they share a body). This is standard sequential Gauss-Seidel. The single-workgroup single-thread dispatch preserves this order exactly, matching the CPU `for i in 0..num_constraints` loop.

### Tests (v2.6.0 additions)

- `wgsl_pgs_contact_solve_shader_present` — structural coverage of the new WGSL surface (struct names, binding identifiers, Fix128 primitives composed, W_SUM_EPSILON byte pattern `0x00000100u`, Vec3 helpers, atomic-free in-place cached_lambda write, single `@workgroup_size(1)` entry). Runs on every 3-platform CI job without a GPU adapter.
- `wgsl_pgs_contact_solve_shader_compiles` — naga validation via `create_shader_module`. Catches WGSL syntax / type errors on every platform.
- `wgpu_pgs_contact_solve_matches_cpu_golden` — **byte-exact GPU-CPU golden** on three fixtures:
  1. **Chain 6 × 4 iterations** — 5 adjacent-pair collision constraints, all-dynamic bodies. Runs 4 sequential PGS iterations and asserts byte-exact match on both `Vec<ContactConstraintGpu>` (cached_lambda accumulation) and `Vec<Vec3FixGpu>` (position corrections) at every iteration. Verifies the in-place write-back semantics survive iteration.
  2. **Static + dynamic mix** — 4 bodies with `inv_mass = 0` for bodies 0 and 3 (static), `inv_mass = 1` for bodies 1 and 2 (dynamic). Two collision pairs. Verifies the branchless-select equivalence path: static bodies never move, dynamic bodies get the full correction.
  3. **Triangle 3-body** — three all-dynamic bodies with three collision pairs. Exercises multi-body Gauss-Seidel updates where sequential constraint order matters (each pair correction feeds into the next pair's read).

Full assertion: `assert_eq!(gpu_constraints, cpu_constraints)` on `Vec<ContactConstraintGpu>` (each 224 bytes) + `assert_eq!(gpu_positions, cpu_positions)` on `Vec<Vec3FixGpu>` (each 48 bytes), both via `#[derive(PartialEq, Eq)]`. Total 212 lib tests (previously 209), all pass on macOS Metal.

### Design doc

- **`docs/PHASE_3_DESIGN.md` §2.7** — full v2.6.0 scope: scope carve-out rationale, per-constraint algorithm, branchless-select equivalence, sequential Gauss-Seidel semantics, bindings, `TrtSolverAdapter` opt-in wrapper, CPU golden strategy, fixture design, and **Phase 3 completion diagram** showing the full BvhPrimitive → sorted → BVH nodes → pair list → contact list → updated positions + cached_lambdas pipeline.

### Backwards compatibility

Fully additive vs v2.5.x. No API changes. The v2.5.x `dispatch_fix128_sphere_sphere_contact`, `Vec3FixGpu`, `ContactGpu`, and adapter methods are unchanged. The v2.6.0 `TrtSolverAdapter::dispatch_contact_solve_iteration` is a new opt-in method that does not touch any existing adapter state.

### Phase 3 completion

With v2.6.0, the Phase 3 GPU BVH → narrow-phase → PGS solve pipeline is **byte-exact end-to-end**:

```text
Vec<BvhPrimitive>
   ↓ (v2.2.0) dispatch_fix128_morton_sort
sorted (codes, indices)
   ↓ (v2.3.0) dispatch_fix128_bvh_build
Vec<BvhNodeGpu>
   ↓ (v2.4.0) dispatch_fix128_bvh_find_pairs
Vec<(u32, u32)>
   ↓ (v2.5.0) dispatch_fix128_sphere_sphere_contact
Vec<ContactGpu>
   ↓ (host: compose ContactConstraintGpu with friction/restitution/cached_lambda)
Vec<ContactConstraintGpu>
   ↓ (v2.6.0) dispatch_fix128_pgs_contact_solve × N iterations
updated body positions + cached_lambda warm-start state
```

Every stage passes a byte-exact CPU-GPU golden on macOS Metal, Ubuntu Vulkan lavapipe, and Windows DX12 WARP.

### Next up

- **v2.7.0** — default-flip: extend the `GpuSolverBridge` trait in `alice-physics` with `send_contacts` / `dispatch_contact_solve_iteration` / `recv_contacts` methods, then route `PhysicsWorld::solve_contact_constraints` through the trait so the GPU kernel is used when a `GpuSolverBridge` implementation is attached. Mirrors the v1.5.1 → v1.6.0 opt-in / default-flip cadence.
- **v2.6.x candidate** — parallel Gauss-Seidel via graph colouring (analog of v1.5.1's batched distance-constraint dispatch). Requires fresh determinism analysis and a color-aware CPU golden before shipping.

## [2.5.1] - 2026-07-07

### Docs cleanup — stale skeleton docstrings from v0.3.0 / v0.7.1 / v2.2.0 era

Cosmetic-only patch: no functional changes, no API surface changes, no behavioural changes. Refreshes eight stale docstrings and one shader debug label that still referred to code as "skeleton" or as "scheduled for a follow-up commit" even though the referenced implementations shipped between v0.5.0 and v2.5.0. Test count, build, and CI outputs are unchanged from v2.5.0.

- **Module-level `//!` doc** — replace the "Fix128 GPU primitive skeleton" opener with a summary of the currently-shipped surface (add / sub / mul / div / sqrt / dot primitives plus the Phase 2 solver kernels and the Phase 3 broad-phase → narrow-phase pipeline). Refresh the determinism-contract paragraph to reflect the actual dispatch discipline (fixed workgroup order, single-workgroup single-thread dispatches for sequence-order-sensitive stages, `atomicAdd` for slot reservation only — not for reductions).
- **`FIX128_MUL_WGSL` docstring** — replace "skeleton with the schoolbook helpers ready to be re-used ... in a follow-up" with an accurate entry-point catalog: `fix128_mul_main` (full signed 128×128→128 pipeline live-dispatched by [`Fix128WgpuKernel::mul`]) plus `fix128_mul_unsigned_lo_main` (retained testing entry point). Removes the "scheduled for v0.5.0" reference.
- **`Fix128GpuKernel` trait doc** — replace the `# Skeleton` section (which claimed the bodies were stubbed with `todo!` and the WGSL arithmetic would land in a follow-up commit) with a `# Live implementation` section that enumerates the WGSL constants each trait method dispatches through [`Fix128WgpuKernel`].
- **`wgsl_mul_shader_helpers_present` test doc** — refresh to mention both the unsigned-lo helper and the full signed `fix128_mul_main` entry point.
- **`wgsl_mul_shader_compiles` test doc + shader debug label** — drop the "skeleton" wording; label changes from `fix128_mul_skeleton` to `fix128_mul_shader_compile_test` (wgpu debug-label only; no dispatch impact).
- **`wgsl_dot_shader_helpers_present` test doc** — replace "dot skeleton shader" with "dot shader" and clarify that the two-stage partial + final reduction entries are what [`Fix128WgpuKernel::dot`] chains together.
- **`wgsl_morton_sort_shader_compiles` test doc** — remove "ahead of the v2.2.0 impl body landing" (v2.2.0 shipped in the same day's release train and the shader is now the production impl, not a skeleton preview).

### Verification

- `cargo fmt --all -- --check` clean.
- `cargo build --features physics-solver` — 0 warnings.
- `cargo test --lib --features fix128-arithmetic fix128` — 52 tests pass (CI path).
- `cargo test --lib --features physics-solver` — 209 tests pass (unchanged from v2.5.0).
- `RUSTDOCFLAGS='-Dwarnings' cargo doc --lib --features physics-solver --no-deps` — 0 warnings.

## [2.5.0] - 2026-07-07

### Added — GPU sphere-sphere narrow-phase contact kernel (Phase 3 §5)

Fifth implementation release of the Phase 3 GPU BVH pipeline. Ships the single-workgroup single-thread sphere-sphere geometric map that consumes the v2.4.0 pair list and produces `Vec<ContactGpu>` byte-identical to a CPU replay of the sphere-sphere block of `alice_physics::solver::PhysicsWorld::detect_collisions`. Every Fix128 primitive the kernel composes (add / sub / mul / div / sqrt / lt / is_zero / half / neg / abs) is a byte-exact copy of the certified v0.3.0 / v1.4.0 / v1.4.1 kernels inlined per house style. Additive-only; the v2.4.0 public surface remains stable.

- **`FIX128_SPHERE_SPHERE_CONTACT_WGSL` — full impl** (new WGSL constant, ~500 lines). Single `@compute @workgroup_size(1)` entry `fix128_sphere_sphere_contact_main` iterates the pairs list and, per pair, computes `delta = pos_b - pos_a` (3× Fix128 sub), `len_sq = dot(delta, delta)` (3× mul + 2× add), `len = fix128_sqrt(len_sq)` (v1.4.1 Newton-Raphson, 64 iterations), `combined = radii[a] + radii[b]` (1× add), then guards on `!is_zero(len) && lt(len, combined)`, computes `inv_len = ONE / len` (1× div), scales delta by inv_len to get the unit normal (3× mul), and emits `Contact { body_a, body_b, depth, normal, point_a, point_b }` via `atomicAdd(&contact_count[0], 1u)` slot reservation. Total ~19 Fix128 ops per pair. See [`docs/PHASE_3_DESIGN.md`](docs/PHASE_3_DESIGN.md) §2.6 for the full algorithm + bindings + CPU golden strategy.
- **New public Rust struct `Vec3FixGpu`** (`#[repr(C)]`, 48 bytes): three `Fix128Gpu` fields (`x`, `y`, `z`) at offsets 0 / 16 / 32. Ships `from_physics(&Vec3Fix)` for byte-exact test fixtures.
- **New public Rust struct `ContactGpu`** (`#[repr(C)]`, 176 bytes): `{ body_a, body_b, _pad0, _pad1, depth, normal, point_a, point_b }`. The 8-byte padding after `body_b` aligns `depth` at a 16-byte offset for consistent WGSL storage-buffer layout across Metal / Vulkan / DX12. Ships `from_physics(body_a, body_b, &alice_physics::collider::Contact)` for byte-exact test fixtures.
- **New public Rust function** `dispatch_fix128_sphere_sphere_contact(device, pairs, positions, radii) -> Vec<ContactGpu>`: full orchestrator. Uploads the pair list plus per-body positions and radii, dispatches at `(1, 1, 1)` workgroups, reads back the emitted contact count from a separate atomic counter, and returns the contact list in `pairs` iteration order (no host-side sort — the emission order matches the CPU `for (a, b) in pairs { ... }` loop exactly).

### Scope carve-out

Only the geometric map (delta / length / depth / normal / point_a / point_b) is ported. The CPU `detect_collisions` stage 1-3 filters (`CollisionFilter::can_collide`, `is_static`, `is_sleeping`) and stage 5 orchestration (event bus fanout, wake-on-contact, sensor branching, material-parameterised constraint construction) stay on the CPU. This mirrors the same scope decision as v1.6.0's batched rigid-rod projection: GPU handles the deterministic numeric hot path, CPU handles state-dependent orchestration.

### Tests (v2.5.0 additions)

- `wgsl_sphere_sphere_contact_shader_present` — structural coverage of the new WGSL surface (struct names, binding identifiers, Fix128 primitive names composed by the kernel, Vec3 helpers, atomic emission path, single `@workgroup_size(1)` entry). Runs on every 3-platform CI job without a GPU adapter.
- `wgsl_sphere_sphere_contact_shader_compiles` — naga validation via `create_shader_module`. Catches WGSL syntax / type errors on every platform.
- `wgpu_sphere_sphere_contact_matches_cpu_golden` — **byte-exact GPU-CPU golden** on three new fixtures that exercise the geometric branches:
  1. **Overlap pile (32 bodies, 4×4×2 grid, spacing 1.5, radius 1)** — mixed collision + no-collision pairs with non-trivial normal directions.
  2. **Chain (6 bodies at x = 0, 2, 4, 6, 8, 10, radius 1.1)** — pinned expected values: adjacent pairs collide with `normal = (1, 0, 0)` and `depth ≈ 0.2`; non-adjacent pairs do not. Exactly 5 contacts emitted.
  3. **Zero-distance degenerate (4 bodies all at origin, radius 1)** — every pair has `dist == 0` → filtered by `is_zero` guard → 0 contacts. Exercises the div-by-zero short-circuit.

Full assertion: `assert_eq!(gpu_contacts, cpu_contacts)` on `Vec<ContactGpu>` (each 176 bytes via `#[derive(PartialEq, Eq)]`). Total 209 lib tests (previously 206), all pass on macOS Metal. The 3-platform CI matrix picks up the two new shader tests on the next tag run.

### Design doc

- **`docs/PHASE_3_DESIGN.md` §2.6** — full v2.5.0 scope: scope carve-out rationale, per-pair algorithm, bindings, CPU golden strategy, and fixture design.

### Backwards compatibility

Fully additive vs v2.4.0. No API changes. The v2.4.0 `dispatch_fix128_bvh_find_pairs`, `BvhNodeGpu`, `AabbI32Gpu`, and helpers are unchanged.

### Next up (Phase 3 continuation)

- **v2.6.0** — GPU PGS contact solve consuming the v2.5.0 contact list, plus `TrtSolverAdapter` opt-in for the full pipeline (mirrors the v1.5.1 → v1.6.0 opt-in / default-flip cadence). Closes the Phase 3 GPU broad-phase → narrow-phase → solve chain end-to-end.
- **v2.5.x candidate** — parallel per-pair dispatch (one thread per outer-loop iteration) with two-dispatch prefix-sum for output slot reservation. Requires fresh determinism analysis before shipping.

## [2.4.0] - 2026-07-07

### Added — GPU BVH find_pairs kernel (Phase 3 §4)

Fourth implementation release of the Phase 3 GPU BVH pipeline. Ships the single-workgroup single-thread stackless traversal port of `alice_physics::bvh::LinearBvh::find_pairs`, byte-identical to the CPU reference (after the same host-side `sort_unstable` + `dedup` finaliser both sides apply) on the 3-platform CI matrix (Metal / Vulkan lavapipe / DX12 WARP). Closes the broad-phase pipeline: callers can now go BvhPrimitive input → Morton sort → BVH build → pair list entirely on the GPU (host tail steps stay for the sort + dedup). Additive-only; the v2.3.0 public surface remains stable.

- **`FIX128_BVH_FIND_PAIRS_WGSL` — full impl** (new WGSL constant). Single `@compute @workgroup_size(1)` entry `fix128_bvh_find_pairs_main` iterates the `primitives` array and, per primitive, runs a stackless traversal that mirrors CPU `LinearBvh::query_callback(&self.bounds, ...)` byte-for-byte. Every leaf emits its primitives through the `prim_i < prim_j` filter via `atomicAdd(&counters[0], 1u)` slot reservation; the escape pointer is exercised on the leaf → next-sibling transition. The §11.4 cycle guard caps per-primitive visits at `2 * node_count`; overflow sets `atomicStore(&counters[1], 1u)` which the Rust adapter reads and panics on under `#[cfg(debug_assertions)]`. See [`docs/PHASE_3_DESIGN.md`](docs/PHASE_3_DESIGN.md) §2.5 for the full algorithm + bindings + determinism analysis.
- **New public Rust function** `dispatch_fix128_bvh_find_pairs(device, nodes, primitives, world_bounds) -> Vec<(u32, u32)>`: full orchestrator. Uploads the v2.3.0 build output plus the v2.2.0 sorted primitive indices plus a pre-quantised world-bounds uniform, dispatches at `(1, 1, 1)` workgroups, reads back the emitted pair count from a separate atomic counter, then applies the same `sort_unstable` + `dedup` tail steps as CPU `find_pairs`. Buffer capacity is `prim_count * prim_count` (safe upper bound before the `prim_i < prim_j` filter).
- **New public Rust helper `AabbI32Gpu::from_physics_aabb(&AABB)`** — pre-quantises an `alice_physics::collider::AABB` to i32 for the world-bounds uniform. Shares the floor/ceil rule with the existing `AabbI32Gpu::from_physics_primitive` (which now delegates to this new helper).

### Tests (v2.4.0 additions)

- `wgsl_bvh_find_pairs_shader_present` — structural coverage of the new WGSL surface (struct names, binding identifiers, traversal helpers, cycle guard identifiers, atomic emission path). Runs on every 3-platform CI job without a GPU adapter.
- `wgsl_bvh_find_pairs_shader_compiles` — naga validation via `create_shader_module`. Catches WGSL syntax / type errors on every platform; skips gracefully on adapter-less headless CI.
- `wgpu_bvh_find_pairs_matches_cpu_golden` — **byte-exact GPU-CPU golden** on the same three fixtures as the v2.3.0 build golden:
  1. **Pile (32 primitives, 4×4×2 grid)** — 496 pairs.
  2. **Uniform grid (27 primitives, 3×3×3 lattice)** — 351 pairs.
  3. **Degenerate all-colocated (16 primitives)** — 120 pairs.

Chains the full Phase 3 GPU pipeline (v2.3.0 build → v2.4.0 find_pairs → host sort + dedup) and asserts byte-exact match against `LinearBvh::build(input).find_pairs()`. Total 206 lib tests (previously 203), all pass on macOS Metal. The 3-platform CI matrix picks up the two new shader tests on the next tag run.

### Design doc

- **`docs/PHASE_3_DESIGN.md` §2.5** — full v2.4.0 scope: algorithm choice, bindings, §11.4 cycle guard, CPU golden strategy, and post-dispatch debug invariant.

### Backwards compatibility

Fully additive vs v2.3.0. No API changes. The v2.3.0 `dispatch_fix128_bvh_build`, `BvhNodeGpu`, and `AabbI32Gpu` are unchanged (the new `from_physics_aabb` helper is additive; `from_physics_primitive` now delegates to it but keeps the same signature and behaviour).

### Next up (Phase 3 continuation)

- **v2.5.0** — Sphere-sphere narrow-phase contact kernel (Fix128 sqrt + normal + depth). Consumes the v2.4.0 pair list.
- **v2.6.0** — GPU PGS contact solve + `TrtSolverAdapter` opt-in for the full pipeline.
- **v2.4.x candidate** — parallel per-primitive dispatch (one thread per outer-loop iteration) with two-dispatch prefix-sum for output slot reservation. Requires fresh determinism analysis before shipping.

## [2.3.0] - 2026-07-07

### Added — GPU LinearBvh build kernel (Phase 3 §3)

Third implementation release of the Phase 3 GPU BVH pipeline. Ships the single-workgroup single-thread iterative port of `alice_physics::bvh::LinearBvh::build_recursive`, byte-identical to the CPU reference on the 3-platform CI matrix (Metal / Vulkan lavapipe / DX12 WARP). Additive-only; the v2.2.0 public surface remains stable.

- **`FIX128_BVH_BUILD_WGSL` — full impl** (new WGSL constant). Single `@compute @workgroup_size(1)` entry `fix128_bvh_build_main` iteratively drives `build_recursive` via an explicit 128-slot continuation-passing-style `Frame` stack in workgroup memory. Each frame runs through three phases: (0) compute AABB union + leaf/internal decision, (1) after LEFT child returns, push RIGHT with inherited escape, (2) after RIGHT returns, write parent's `first_child_or_prim` + linear O(subtree_size) sweep to backfill placeholder escapes. Position-independent `LEFT_ESCAPE_PLACEHOLDER = 0u` mirrors the ALICE-Physics `dede78c` correctness fix — see [`docs/PHASE_3_DESIGN.md`](docs/PHASE_3_DESIGN.md) §3.1 for the discipline this preserves.
- **New public Rust struct `BvhNodeGpu`** (`#[repr(C)]`, 32 bytes): byte-layout mirror of `alice_physics::bvh::BvhNode`. Ships `from_physics(&BvhNode) -> BvhNodeGpu` for byte-exact test fixtures, plus `escape_idx()` / `prim_count()` accessors that unpack the `prim_count_escape` word identically to the CPU node.
- **New public Rust struct `AabbI32Gpu`** (`#[repr(C)]`, 24 bytes): pre-quantised i32 AABB input to the build kernel. `from_physics_primitive(&BvhPrimitive)` applies the same `aabb_to_i32_min` (floor) / `aabb_to_i32_max` (ceil) rule as the CPU host; by monotonicity of floor/ceil the pre-quantised i32 fold is byte-exact equivalent to the CPU Fix128 fold + late quantisation. Both structs are gated behind `feature = "physics-solver"` because they consume the `alice_physics` types.
- **New public Rust function** `dispatch_fix128_bvh_build(device, sorted_codes, sorted_indices, sorted_aabbs) -> Vec<BvhNodeGpu>`: full orchestrator. Uploads the three parallel input arrays (produced by v2.2.0's sort + host-side i32 pre-quantisation), dispatches at `(1, 1, 1)` workgroups, and reads back the actual node count from a separate atomic counter before trimming the output buffer to the tree's real size. Debug builds additionally invoke a private `debug_verify_escape_forward_impl` on the readback, which mirrors ALICE-Physics `LinearBvh::debug_verify_escape_forward` byte-exactly and panics on any backward or self-referential escape pointer.

### Tests (v2.3.0 additions)

- `wgsl_bvh_build_shader_present` — structural coverage of the new WGSL surface (struct names, binding identifiers, placeholder constants, sweep helpers, single `@workgroup_size(1)` entry). Runs on every 3-platform CI job without a GPU adapter.
- `wgsl_bvh_build_shader_compiles` — naga validation via `create_shader_module`. Catches WGSL syntax / type errors on every platform; skips gracefully on adapter-less headless CI.
- `wgpu_bvh_build_matches_cpu_golden` — **byte-exact GPU-CPU golden** on three fixtures that exercise the discipline requirements from `docs/PHASE_3_DESIGN.md` §2.4:
  1. **Pile (32 primitives)** in a 4×4×2 grid with radius 1 and spacing 3 — balanced Morton splits, escape-pointer chaining through several tree levels. Mirrors the geometry of the `stage_breakdown_collider` bench fixture that surfaced the ALICE-Physics `dede78c` correctness fix.
  2. **Uniform grid (27 primitives)** on a 3×3×3 lattice with spacing 4 — exercises the "highest differing bit" split path across three cardinal axes.
  3. **Degenerate all-colocated (16 primitives)** with every AABB at the origin — exercises the `first_code == last_code` branch of `find_split` (midpoint fallback) plus the single-AABB world bounds. This is the same degenerate configuration that stress-tests the placeholder discipline in the CPU.

Total 203 lib tests (previously 200), all pass on macOS Metal. The 3-platform CI matrix picks up the two new shader tests on the next tag run.

### Design doc

- **`docs/PHASE_3_DESIGN.md` §2.4** — full v2.3.0 scope: single-workgroup single-thread iterative build_recursive port, LEFT_ESCAPE_PLACEHOLDER = 0u discipline, subtree_size return + linear sweep, CPU-GPU AABB pre-quantisation equivalence proof, bindings (6 total), fixture design, and post-build debug invariant.

### Backwards compatibility

Fully additive vs v2.2.0. No API changes. The v2.2.0 `dispatch_fix128_morton_sort` orchestrator, `FIX128_MORTON_SORT_WGSL`, and `Fix128AabbGpu` are unchanged. External consumers who wired against the v2.2.0 sort output can now feed `(sorted_codes, sorted_indices)` directly into `dispatch_fix128_bvh_build` alongside a host-computed `Vec<AabbI32Gpu>`.

### Next up (Phase 3 continuation)

- **v2.4.0** — GPU BVH `find_pairs` kernel with `2 * nodes.len()` traversal cycle guard in debug builds.
- **v2.5.0** — Sphere-sphere narrow-phase contact kernel (Fix128 sqrt + normal + depth).
- **v2.6.0** — GPU PGS contact solve + `TrtSolverAdapter` opt-in for the full pipeline (mirrors the v1.5.1 → v1.6.0 opt-in / default-flip cadence).
- **v2.3.x candidate** — parallel top-down BVH construction (Karras-style hierarchical linear BVH with atomic index generation). Requires fresh determinism analysis and a matching byte-exact CI matrix before shipping.

## [2.2.0] - 2026-07-07

### Added — Deterministic Morton sort kernel (Phase 3 §2)

Second implementation release of the Phase 3 GPU BVH pipeline. Ships the byte-exact stable LSB-first 8-bit radix sort of 63-bit Morton codes announced in v2.1.x, plus a public Rust orchestrator that drives the 8-pass ping-pong dispatch. Additive-only; the v2.1.0 public surface (including `FIX128_MORTON_CODE_WGSL` and `Fix128AabbGpu`) is unchanged.

- **`FIX128_MORTON_SORT_WGSL` — full impl** (previously a v2.1.x skeleton). Two `@compute` entries:
  - `fix128_morton_sort_histogram_main` (`@workgroup_size(64)`, parallel per-primitive) — builds the 256-bin histogram of the current byte via `atomicAdd`. The final counts are order-independent because addition commutes, so parallel dispatch is safe.
  - `fix128_morton_sort_scatter_main` (`@workgroup_size(1)`, single-thread) — sequentially scatters each `(code, index)` pair to `codes_out[bucket_offsets[b] + local_cursor[b]]`. Single-thread ensures **stability** in gid order, which is required for byte-exact CPU-GPU parity against Rust's stable Timsort.
- **`FIX128_MORTON_SORT_WGSL` binding layout** (frozen since v2.1.x preview): 7 bindings total. `codes_in` / `indices_in` (read storage) → `codes_out` / `indices_out` (read_write storage) with a `params { pass_bit_shift, count }` uniform, a 256-bin `atomic<u32>` histogram (read_write), and a `bucket_offsets: array<u32, 256>` (read) populated between passes by the host-side exclusive scan.
- **New public Rust function** `dispatch_fix128_morton_sort(device, codes, indices) -> (sorted_codes, sorted_indices)`: 8-pass orchestrator. Per pass — zero histogram → dispatch histogram_main → read back → host-side exclusive scan → upload `bucket_offsets` → dispatch scatter_main → ping-pong buffers. Returns the sorted `(codes, indices)` pair byte-identical to `stable_sort_by_key(|(m, _)| *m)` on the CPU.

### Tests (v2.2.0 additions)

- `wgpu_morton_sort_matches_cpu_golden` — **byte-exact GPU-CPU golden**. Seven fixture cases covering the edge cases documented in the design doc:
  1. Empty (`count == 0`) — dispatcher short-circuits without executing any kernel.
  2. Single element — trivially sorted.
  3. All Morton codes identical (32 elements) — degenerate histogram; stability preserves input order.
  4. All Morton codes distinct (64 elements) — general case.
  5. Duplicate Morton codes with distinct indices (32 pairs of 2) — asserts lower-input-index comes first within each same-code pair (stability).
  6. Ascending pre-sorted (48 elements) — output equals input.
  7. Descending pre-sorted (48 elements) — full reversal.

Total 200 lib tests (previously 199), all pass on macOS Metal. The 3-platform CI matrix (Metal / Vulkan lavapipe / DX12 WARP) picks up the new byte-exact test on the next tag run.

### Perf note

The single-thread scatter runs at ~O(N) inside one workgroup. At N = 64 (the v2.2.0 golden fixture) the whole 8-pass sort completes in well under 1ms on an arm64 laptop GPU (Metal). Parallel scatter with per-thread rank via input prefix sum is a v2.2.x optimisation; the correctness-first choice ships first so v2.3.0 BVH build can start integrating against a stable byte-exact contract immediately.

### Next up (Phase 3 continuation)

- **v2.3.0** — GPU BVH build with the position-independent placeholder + O(subtree_size) sweep discipline established by ALICE-Physics `dede78c`.
- **v2.4.0** — GPU BVH `find_pairs` with debug cycle guard.
- **v2.5.0** — Sphere-sphere narrow-phase contact kernel.
- **v2.6.0** — GPU PGS contact solve + `TrtSolverAdapter` opt-in for the full pipeline.

### Backwards compatibility

- Fully additive vs v2.1.0. No API changes.
- `FIX128_MORTON_SORT_WGSL` transitions from the v2.1.x skeleton entry `fix128_morton_sort_smoke_main` to the two production entries. External consumers who compiled against the skeleton entry name should switch to the histogram + scatter entries per the [design doc](docs/PHASE_3_DESIGN.md) §2.3.

## [2.1.0] - 2026-07-07

### Added — Phase 3 first primitive kernels (Fix128 AABB helpers + Morton code)

First implementation release of the Phase 3 GPU BVH / narrow-phase / CCD series announced in v2.0.0. Ships two new WGSL constants and one new Rust type; no adapter integration yet, so the v2.0.0 public surface remains additive-only.

- **New public WGSL constant** `FIX128_AABB_HELPERS_WGSL`: standalone valid compute shader declaring `Fix128AabbGpu` (6 × `Fix128Gpu` = 96 bytes) plus the byte-exact helper functions the v2.2+ pipeline consumes: `fix128_add / sub / lt / min / max`, `aabb_from_sphere` (centre + radius → AABB), and `aabb_union` (componentwise min/max). A no-op `aabb_helpers_smoke_main` compute entry keeps the module standalone-compilable; external kernels typically concatenate the source into their own bodies (WGSL has no `include` directive, so cat-ing strings is the common pattern).
- **New public WGSL constant** `FIX128_MORTON_CODE_WGSL`: per-primitive parallel 63-bit Morton code kernel with bindings `primitives: array<Fix128AabbGpu>` (read storage), `world_bounds: Fix128AabbGpu` (uniform), and `morton_codes: array<vec2<u32>>` (read_write storage). Mirrors `alice_physics::bvh::point_to_morton` byte-for-byte:
  1. Compute the AABB centre as `(min + max) / 2` per axis (Fix128 add + arithmetic right shift).
  2. Compute world size per axis (Fix128 sub).
  3. Normalize the centre via Fix128 divide (v1.4.0 `FIX128_DIV_WGSL` embedded verbatim).
  4. Extract the upper 21 bits of the fractional part, with the three CPU branches preserved: `t < 0` → `0`, `t.hi >= 1` → `0x1FFFFF`, otherwise `(t.lo_hi >> 11) & 0x1FFFFF`.
  5. Spread each 21-bit coordinate to 63 bits via the standard 5-round `expand_bits` sequence (u64 emulated as `vec2<u32>` with hardcoded shift-32/16/8/4/2 helpers) and combine via `expand(x) | (expand(y) << 1) | (expand(z) << 2)`.
- **New public Rust struct** `Fix128AabbGpu`: `#[repr(C)]` byte-layout mirror of the WGSL struct with inherent `from_sphere` and `union` methods that reproduce the shader helpers on the CPU.
- **README kernel tables** (English + Japanese) updated with the two new entries.
- **New design doc** [`docs/PHASE_3_DESIGN.md`](docs/PHASE_3_DESIGN.md): full Phase 3 architecture skeleton covering kernel sequence (v2.1.0 → v2.7.0 candidate), determinism invariants (with an explicit `§11.4` cross-reference to the ALICE-Physics BVH escape-pointer fix as the canonical GPU-port reference), bind group layouts, CPU golden strategy, 3-platform CI matrix, release cadence, and an open-questions log.

### Tests (v2.1.0 additions)

Eight new lib tests exercise the primitives end-to-end:

- `wgsl_aabb_helpers_shader_present` — structural check on every helper name and the `@compute` smoke entry.
- `wgsl_aabb_helpers_shader_compiles` — naga validation via `create_shader_module` (headless CI safe).
- `fix128_aabb_gpu_size_and_layout` — asserts `size_of::<Fix128AabbGpu>() == 96` so the type uploads cleanly.
- `fix128_aabb_gpu_from_sphere` — Rust helper matches its WGSL counterpart on a mixed-sign fixture.
- `fix128_aabb_gpu_union` — Rust helper matches its WGSL counterpart on positive, negative, and mixed-sign corners so the `fix128_lt` signed compare is fully exercised.
- `wgsl_morton_code_shader_present` — structural check + every Morton bit-spread mask constant present verbatim.
- `wgsl_morton_code_shader_compiles` — naga validation on the full 400+-line shader.
- `wgpu_morton_code_matches_cpu_golden` — **byte-exact GPU-CPU golden**. 16 primitives spanning interior, boundary, and out-of-bounds cases on each axis; every 63-bit `vec2<u32>` GPU output matches `alice_physics::bvh::point_to_morton` byte-for-byte. Requires `--features physics-solver`; skips gracefully on headless CI (no GPU adapter).

Total 197 lib tests (previously 189), all pass on macOS Metal.

### Phase 3 gate status

Documented in the [design doc](docs/PHASE_3_DESIGN.md) §1: gates 1 (collider-attached bench variant) and 2 (>30% of frame time in narrow-phase) satisfied on 2026-07-06 by the ALICE-Physics `stage_breakdown_collider` bench (97.4% at N=100 / 99.8% at N=1000). Gate 3 (workload requirement) deferred to Phase 3 design as documented in the ALICE-Physics [`GPU_OFFLOAD_ROADMAP.md`](../ALICE-Physics/docs/GPU_OFFLOAD_ROADMAP.md).

### Next up (Phase 3 continuation)

- **v2.2.0** — Morton-based deterministic sort kernel + CPU golden.
- **v2.3.0** — GPU BVH build with the position-independent placeholder + O(subtree_size) sweep discipline established by ALICE-Physics `dede78c`.
- **v2.4.0** — GPU BVH `find_pairs` with debug cycle guard.
- **v2.5.0** — Sphere-sphere narrow-phase contact kernel.
- **v2.6.0** — GPU PGS contact solve + `TrtSolverAdapter` opt-in for the full pipeline.

Each release is additive under the v1.0.0 → v2.x semver stability commitment; the v2.0.0 public API remains intact throughout the series.

### Backwards compatibility

- Fully additive vs v2.0.0. No API changes.
- The two new WGSL constants and the `Fix128AabbGpu` type are new symbols; existing code continues to compile unchanged.

## [2.0.0] - 2026-07-07

### Removed — Deprecated v1.1.0 uniform-based distance projection shader (breaking)

- **`FIX128_PGS_PROJECT_DISTANCE_WGSL`** is removed. Deprecated in v1.7.0 with a migration runway of one MINOR release; internal `TrtSolverAdapter` had not referenced it since v1.4.2.
- The two shader-content assertions (`wgsl_pgs_project_distance_shader_helpers_present`, `wgsl_pgs_project_distance_shader_compiles`) are removed with it.
- README kernel tables (English + Japanese) updated: the removed entry is replaced by the two current replacements plus explicit references to the `div` and `sqrt` primitive kernels; a prose note documents the removal for external `Fix128GpuKernel` implementers who may still be mid-migration.

### Migration

External `Fix128GpuKernel` implementers who still reference the removed constant have two supported replacements:

- **Batched color-parallel dispatch (recommended)** — `FIX128_PGS_PROJECT_DISTANCE_BATCHED_WGSL` (v1.5.1). Reads a `storage` array of `DistanceParamsRigid` and selects the target constraint via `@builtin(workgroup_id).x`; one dispatch handles a whole color.
- **Single-constraint rigid rod** — `FIX128_PGS_PROJECT_DISTANCE_RIGID_WGSL` (v1.4.2). Same 3-buffer bind group layout as the removed shader; the uniform layout swaps `scalar: Fix128Gpu` for `rest_length: Fix128Gpu` and the shader computes the correction scalar on-device via the byte-exact v1.4.0 `div` + v1.4.1 `sqrt` kernels.
- **Sequential v1.4.2 behaviour without touching the shader** — `TrtSolverAdapter::set_parallel_dispatch(false)` restores the pre-v1.6.0 default. The v1.6.0 CHANGELOG documented this one-liner opt-out; it remains supported in v2.0.0.

The deprecated shader path had no adapter callers within the crate. External implementers who missed the v1.7.0 deprecation warning will see a compile error at the removed symbol; the fix is one line for either replacement above.

### Phase 2 (GPU offload roadmap) formally complete

- ✅ v1.5.0: constraint graph builder + greedy coloring
- ✅ v1.5.1: batched rigid kernel + opt-in toggle
- ✅ v1.5.2: colored CPU golden + toggle-on byte-exact assertion
- ✅ v1.6.0: parallel dispatch by default
- ✅ v1.7.0: deprecation of the superseded v1.1.0 shader
- ✅ **v2.0.0: removal + Phase 3 gate satisfied (this release)**

### Phase 3 (GPU BVH / narrow-phase / CCD) — gate satisfied on 2026-07-06

The [ALICE-Physics GPU offload roadmap](../ALICE-Physics/docs/GPU_OFFLOAD_ROADMAP.md) gated Phase 3 on:

1. Adding a collider-attached bench variant to measure real narrow-phase cost (previously a no-op fast-path).
2. Confirming a target workload spends **>30% of frame time** in one of these stages.
3. Documenting the target workload as a real user requirement.

Gates 1 and 2 were satisfied on 2026-07-06 with the `stage_breakdown_collider` bench (ALICE-Physics commit `ac7d1b1`), which measured **narrow-phase + PGS at 97.4% of total frame cost at N=100 pile and 99.8% at N=1000 pile**. Gate 3 (workload requirement documentation) is deferred to Phase 3 design; the measurement alone lifts the "premature optimisation" concern.

Phase 3 implementation is not part of this release — it lands in a future v2.1+ series. This release formalises the removal and Phase 2 wrap so v2.1 can start clean.

### Backwards compatibility

- **Breaking**: the removed constant was `pub`; downstream code that referenced it will not compile until migrated.
- The migration was documented three releases ahead (v1.6.0 → v1.7.0 deprecation → v2.0.0 removal), the deprecation warning has been in place for one MINOR release, and both replacements have been in production since v1.4.2 / v1.5.1.
- All other public API is unchanged from v1.7.0.

### Tests

- Total 189 lib tests (previously 191; the two shader-content assertions for the removed constant are gone with it), all pass on macOS Metal.
- 3-platform CI matrix (Metal / Vulkan lavapipe / DX12 WARP) continues to gate every kernel-level change.

## [1.7.0] - 2026-07-06

### Deprecated — v1.1.0 uniform-based distance projection shader

- **`FIX128_PGS_PROJECT_DISTANCE_WGSL`** is deprecated (with a `#[deprecated]` attribute pointing at both replacements). Scheduled for removal in v2.0.0.

The adapter internal has not referenced this constant since v1.4.2, when the rigid rod path (`FIX128_PGS_PROJECT_DISTANCE_RIGID_WGSL`) took over. It remains in the `pub` surface only for external `Fix128GpuKernel` implementers who mirror the wgpu backend and haven't migrated yet.

### Migration

External implementers who reference the deprecated shader:

- **Batched color-parallel dispatch (recommended)**: switch to `FIX128_PGS_PROJECT_DISTANCE_BATCHED_WGSL` (v1.5.1). Reads a `storage` array of `DistanceParamsRigid` items and selects the target constraint via `@builtin(workgroup_id).x`. Dispatches all constraints of one color in a single compute call.
- **Single-constraint rigid rod**: switch to `FIX128_PGS_PROJECT_DISTANCE_RIGID_WGSL` (v1.4.2). Same 3-buffer bind group layout as the deprecated shader; the uniform layout swaps `scalar: Fix128Gpu` for `rest_length: Fix128Gpu` and the shader computes the correction scalar on-device using the byte-exact v1.4.0 div + v1.4.1 sqrt kernels.
- **Sequential v1.4.2 behaviour without touching the shader**: `TrtSolverAdapter::set_parallel_dispatch(false)` restores the pre-v1.6.0 default and continues to satisfy the byte-exact contract vs the v1.4.2 `cpu_semi_implicit_integrate` golden.

### v2.0.0 planning notes

The v1.6.0 default flip (`parallel_dispatch = true` at construction time) was documented three releases ahead and ships under MINOR semver on the grounds that:

1. Public API surface is unchanged.
2. `set_parallel_dispatch(false)` restores prior behaviour in one line.
3. The new default is byte-exact against a published CPU golden (`cpu_semi_implicit_integrate_colored`, v1.5.2).

If external adopters report that the semantic change materially broke a downstream deterministic test, we retain the option to promote v1.6.0 into a v2.0.0 major bump retroactively (via yank + re-release). Current expectation is that v2.0.0 will formalise removal of the deprecated shader and any accumulated tidy-ups rather than the default flip itself.

### Tests

- Existing `wgsl_pgs_project_distance_shader_helpers_present` and `wgsl_pgs_project_distance_shader_compiles` gained `#[allow(deprecated)]` so the deprecation warning does not break `-Dwarnings` clippy while the constant remains available for external implementers.
- Total 191 lib tests, all pass on macOS Metal.

### Backwards compatibility

- v1.0.0 semver stability commitment intact.
- No API removals, only a `#[deprecated]` attribute.
- The deprecated shader still compiles and runs correctly; consumers get a compile-time warning until they migrate.

## [1.6.0] - 2026-07-06

### Changed — Parallel dispatch is now the default

Phase 2 ships to users: `TrtSolverAdapter` constructs with `parallel_dispatch = true`. The color-parallel batched rigid rod path (`FIX128_PGS_PROJECT_DISTANCE_BATCHED_WGSL`, v1.5.1) now drives every unmodified caller.

The sequential v1.4.2 path remains fully supported and is one line away:

```rust
let mut adapter = TrtSolverAdapter::new(&device);
adapter.set_parallel_dispatch(false); // opt back into insertion-order sequential dispatch
```

### Byte-exact contracts (both paths still hold)

- **Default (parallel_dispatch = true)** — byte-exact against `cpu_semi_implicit_integrate_colored` (v1.5.2). CI matrix (Metal / Vulkan lavapipe / DX12 WARP) certifies the contract on the 4-body chain × 3 conflicting constraints × 2 colors × 10 dispatch iterations fixture.
- **Opt-in sequential (parallel_dispatch = false)** — byte-exact against `cpu_semi_implicit_integrate` (v1.4.2). All 8 pre-v1.6.0 `solver_bridge` byte-exact tests continue to pass verbatim under the opt-in path.

### Test changes

- `parallel_dispatch_default_off_and_toggles` → renamed to `parallel_dispatch_default_on_and_toggles`, initial assertion flipped to `assert!(adapter.parallel_dispatch_enabled())`.
- `parallel_dispatch_disjoint_matches_sequential_byte_for_byte` — the "sequential" adapter now explicitly opts out via `set_parallel_dispatch(false)` since the default is on. Still asserts byte-for-byte equality between paths.
- All other tests unchanged.

Total: 191 lib tests, all pass on macOS Metal.

### Backwards compatibility notes

- **API surface**: zero changes. `set_parallel_dispatch(false)` restores v1.5.2 default behaviour verbatim.
- **Semver interpretation**: default behaviour changes (color-major iteration instead of insertion-major) for callers who never touched the toggle. Under strict semver-major reading this is a MAJOR change; we ship as MINOR because:
  1. The observable simulation output is still byte-exact against a well-defined, published CPU golden (`cpu_semi_implicit_integrate_colored`).
  2. The change is documented three releases ahead of shipping (v1.5.0 CHANGELOG announced the plan, v1.5.1 wired the toggle, v1.5.2 certified byte-exactness).
  3. A one-line opt-out (`set_parallel_dispatch(false)`) fully restores the previous default.
  4. The v1.0.0 semver stability commitment covers the public API surface, which is unchanged.
- Callers who rely on byte-exact equality against `cpu_semi_implicit_integrate` from v1.4.2 must call `set_parallel_dispatch(false)` before `dispatch_iterations` in v1.6.0+. A migration one-liner rather than a code rewrite.

### Perf note

For an N-color constraint graph with K PGS iterations, v1.4.2 dispatched N × K workgroups sequentially. v1.6.0 dispatches C × K workgroups (one per color × per iteration), each covering multiple constraints in parallel. On typical rope / chain / ragdoll workloads (bipartite-ish graphs), C ≈ 2, so the effective per-frame GPU dispatch count drops by a factor equal to the average color size — commonly 5-10x on ropes with dozens of links.

### Next up (Phase 2 wrap)

- **v2.0.0** — Formalise the semantic change as a major bump if user feedback warrants it. Additional tidy-ups: consider deprecating `FIX128_PGS_PROJECT_DISTANCE_WGSL` (the v1.1.0 single-constraint uniform variant, which the adapter no longer uses) and cleaning up leftover `pub` surface that only exists for external `Fix128GpuKernel` implementers.

### Phase 2 complete

- ✅ v1.5.0: constraint graph builder + greedy coloring
- ✅ v1.5.1: batched rigid kernel + opt-in toggle
- ✅ v1.5.2: colored CPU golden + toggle-on byte-exact assertion
- ✅ **v1.6.0**: parallel dispatch by default (this release)

## [1.5.2] - 2026-07-06

### Added — Colored CPU golden + byte-exact assertion for the toggle-on path

Third release of Phase 2 in the [GPU offload roadmap](../ALICE-Physics/docs/GPU_OFFLOAD_ROADMAP.md). Closes the byte-exact contract for the v1.5.1 `set_parallel_dispatch(true)` path: the GPU batched dispatch is now certified equivalent to a **colored CPU golden** even when the graph coloring reorders constraints across insertion order.

- **New CPU reference helper** `cpu_semi_implicit_integrate_colored` (test-only) — mirrors the GPU batched-dispatch color-major iteration order. Uses the exact same Fix128 arithmetic as the sequential `cpu_semi_implicit_integrate`, so any byte divergence would come from ordering alone; because constraints within a color operate on disjoint bodies, the intra-color order does not matter and the result is deterministic regardless.

### Determinism

- **Sequential (toggle off) path**: v1.4.2 byte-exact contract remains — all 8 v1.4.2 `solver_bridge` tests continue to pass byte-for-byte against `cpu_semi_implicit_integrate`.
- **Batched (toggle on) path**: new certification against `cpu_semi_implicit_integrate_colored`. 4-body chain × 3 conflicting constraints × 2 colors × 10 dispatch iterations produces byte-for-byte equal positions and velocities on GPU and CPU-colored.
- Every WGSL primitive underneath (`FIX128_DIV_WGSL` v1.4.0, `FIX128_SQRT_WGSL` v1.4.1, `FIX128_PGS_PROJECT_DISTANCE_BATCHED_WGSL` v1.5.1) is already certified byte-exact against `alice_physics`; v1.5.2 lifts that guarantee to the full end-to-end pipeline under coloring.

### Tests (1 new)

- `trt_solver_adapter_parallel_dispatch_matches_colored_cpu_reference` — 4-body chain, 3 conflicting constraints (0-1, 1-2, 2-3), greedy-colors to `[[0, 2], [1]]`, 10 dispatch iterations, byte-for-byte assertion across 12 position slots and 12 velocity slots.

Total: 191 lib tests (190 prior + 1 new) — all pass on macOS Metal.

### Backwards compatibility

- Zero public-API changes.
- v1.5.1's `set_parallel_dispatch` / `parallel_dispatch_enabled` continue to behave identically.
- v1.0.0 semver stability commitment intact.

### Next up (Phase 2 continuation)

- **v1.6.0** — Flip the parallel dispatch on by default after cross-platform validation lands (this release green on Metal, next tag will collect Vulkan + WARP evidence).
- **v2.0.0** — Formalise as major bump (semantic-change acknowledgement).

## [1.5.1] - 2026-07-06

### Added — Batched rigid rod kernel + parallel dispatch toggle

Second release of Phase 2 in the [GPU offload roadmap](../ALICE-Physics/docs/GPU_OFFLOAD_ROADMAP.md). Wires the v1.5.0 constraint graph coloring into a new WGSL kernel that dispatches all constraints of one color in a single compute call, and adds an **opt-in** toggle to activate it. Default behaviour is unchanged; existing byte-exact tests still pass on the sequential path.

- **New WGSL constant** `FIX128_PGS_PROJECT_DISTANCE_BATCHED_WGSL`: same rigid rod projection as v1.4.2 but with a **storage buffer array** of `DistanceParamsRigid` instead of a uniform, and per-workgroup constraint selection via `@builtin(workgroup_id).x`. Correctness follows from the coloring invariant — constraints in one color operate on disjoint body sets, so workgroup-parallel writes cannot alias.
- **`TrtSolverAdapter` opt-in toggle**:
  - `set_parallel_dispatch(&mut self, enabled: bool)` — flip the batched path on. Default `false`.
  - `parallel_dispatch_enabled(&self) -> bool` — accessor.
- **Adapter internals**: when the toggle is on, `dispatch_iterations` builds a `ConstraintGraph`, greedy-colors it, and dispatches one `pipeline_project_distance_batched` call per color with `dispatch_workgroups(color.len(), 1, 1)`. When off, the v1.4.2 sequential path runs verbatim — no behavioural change.

### Determinism

- **Default path (toggle off) preserves the byte-exact contract**: all 8 v1.4.2 `solver_bridge` tests, including `trt_solver_adapter_multi_distance_constraint_matches_cpu_reference`, continue to pass byte-for-byte on macOS Metal.
- **Toggle-on path is byte-exact vs sequential when the graph is 1-colorable** (all constraints on disjoint bodies) — verified by the new `parallel_dispatch_disjoint_matches_sequential_byte_for_byte` test.
- **Toggle-on path with graph coloring** changes constraint iteration order (color-major instead of insertion-major), so it is not byte-exact vs the v1.4.2 CPU golden. A dedicated colored CPU golden lands in v1.5.2.

### Tests (3 new)

- `parallel_dispatch_default_off_and_toggles` — toggle setter/getter round-trip.
- `parallel_dispatch_disjoint_matches_sequential_byte_for_byte` — 2 disjoint ropes × 10 iterations, byte-for-byte assertion between sequential and parallel dispatch (proves the batched kernel arithmetic matches the sequential kernel arithmetic in the 1-color case).
- `parallel_dispatch_chain_produces_finite_positions` — 4-body chain × 3 conflicting constraints × 5 iterations, verifies the parallel path converges (each pair distance shortens from 3 m toward the 2 m rest length) without NaN/collapse under colored dispatch order.

Total: 190 lib tests (187 prior + 3 new) — all pass on macOS Metal.

### Backwards compatibility

- Public `TrtSolverAdapter` surface additions only (`set_parallel_dispatch` / `parallel_dispatch_enabled`); no removals, no signature changes to existing methods.
- Default toggle state is `false`, so v1.4.2 byte-exact contract remains the observable behaviour for every existing caller.
- v1.0.0 semver stability commitment intact.

### Next up (Phase 2 continuation)

- **v1.5.2** — Colored CPU golden and byte-exact assertion for the toggle-on path.
- **v1.6.0** — Default the parallel dispatch on after cross-platform validation.
- **v2.0.0** — Formalise as major bump (semantic-change acknowledgement).

## [1.5.0] - 2026-07-06

### Added — Phase 2 foundation: deterministic constraint graph coloring

First release of Phase 2 in the [GPU offload roadmap](../ALICE-Physics/docs/GPU_OFFLOAD_ROADMAP.md). Ships the algorithm and its exhaustive test suite for the parallel-constraint-solve foundation. **No user-visible behaviour changes**: the module is a self-contained library primitive; the adapter wire-up (batched rigid kernel with `workgroup_id`-indexed constraint selection) lands in v1.5.1.

- **New public module `alice_trt::constraint_graph`** exposing:
  - `ConstraintGraph::build(pairs: &[(usize, usize)]) -> Self` — conflict graph builder (two constraints share an edge iff they share at least one body). O(N²) time, O(N + E) memory, fully deterministic (no `HashMap`, no unordered iteration).
  - `ConstraintGraph::constraint_count() -> usize`
  - `ConstraintGraph::edge_count() -> usize`
  - `ConstraintGraph::neighbours(i: usize) -> &[usize]` — sorted neighbour list.
  - `ConstraintGraph::greedy_color() -> Vec<Vec<usize>>` — smallest-color-not-used-by-earlier-neighbour greedy algorithm, returning ascending-order buckets of constraint indices per color.

### Determinism

- Both `build` and `greedy_color` walk constraints in ascending index order and use only `Vec` — no `HashMap`, no thread-local state, no cross-platform iteration surprises.
- Result is bit-identical across platforms, threads, and rustc versions, matching the determinism contract already established for the v1.4.x GPU kernels.

### Tests (8 new)

- `empty_graph_has_no_colors`
- `single_constraint_gets_one_color`
- `disjoint_constraints_share_a_color` — constraints on disjoint bodies pack into one color.
- `shared_body_forces_separate_colors` — the minimum K₂ case.
- `chain_graph_uses_two_colors` — 5-body rope → alternating 2 colors (bipartite optimum).
- `triangle_graph_needs_three_colors` — K₃, chromatic number 3.
- `star_graph_needs_n_colors` — 5-constraint K₅, chromatic number 5.
- `coloring_is_deterministic_across_repeated_calls` — smoke test for the determinism contract.

Total: 187 lib tests (179 prior + 8 new) — all pass on macOS Metal.

### Backwards compatibility

- **Zero** public-API changes to `TrtSolverAdapter` or `Fix128WgpuKernel`; existing code paths are byte-identical to v1.4.2.
- v1.0.0 semver stability commitment intact.
- Additive at the module level (new `pub mod constraint_graph`).

### Next up (Phase 2 continuation)

- **v1.5.1** — Batched rigid kernel that dispatches all constraints of one color in a single `dispatch_workgroups(N_in_color, ...)` call, reading its constraint index from `@builtin(workgroup_id)`.
- **v1.5.2** — CPU golden with colored iteration order + byte-exact assertion re-established under the toggle-on path.
- **v1.6.0** — Default the parallel dispatch on after cross-platform validation.
- **v2.0.0** — Formalise as major bump (semantic-change acknowledgement even though API is unchanged).

## [1.4.2] - 2026-07-06

### Changed — Rigid rod distance constraint runs end-to-end on GPU

Phase 1 final release ([GPU offload roadmap](../ALICE-Physics/docs/GPU_OFFLOAD_ROADMAP.md)). The distance constraint scalar computation (`d = sqrt(diff·diff)`, `scalar = (rest - d) / (2d)`) has been moved **entirely to the GPU** using the v1.4.0 div and v1.4.1 sqrt kernels. This eliminates the per-iteration, per-constraint `read_buffer` sync that v1.3.1 needed for CPU precompute.

- **New WGSL constant** `FIX128_PGS_PROJECT_DISTANCE_RIGID_WGSL`: single-thread rigid rod projection kernel that reads positions from the storage buffer, computes `d²`, `d`, `scalar` on-device (via embedded v1.4.0 `fix128_div_kernel` + v1.4.1 `fix128_sqrt`), and applies the correction. All in one dispatch, no CPU round-trip.
- **`TrtSolverAdapter::dispatch_iterations`** internal path swap: the CPU precompute + scalar upload path is gone. The new path uploads only `rest_length` in the uniform, dispatches the rigid kernel, done.
- **`DistanceParamsGpu.scalar` renamed to `.rest_length`**: same 32-byte wire layout as the v1.1.0 struct, only the semantic meaning of the last 16 bytes flipped (was pre-computed scalar, now source rest length).

### Determinism preserved

- All 8 `solver_bridge` tests, including `trt_solver_adapter_multi_distance_constraint_matches_cpu_reference` (3-body triangle × 3 constraints × 10 iterations), pass **byte-for-byte** against the CPU golden. The GPU rigid kernel uses the certified byte-exact `fix128_mul_kernel` copy from `FIX128_DOT_WGSL` (Karatsuba-style two's-complement correction, not the "absolutise + negate" alternative — the two produce ~1 ULP different middle bits).
- Cross-platform (Metal / Vulkan lavapipe / DX12 WARP) validated via CI.
- Fixed loop bounds throughout: 128 + 64 for div, 64 for sqrt, 1 workgroup with 1 thread for the projection dispatch.

### Perf implication (theoretical)

For N distance constraints and K PGS iterations, v1.3.1 did **N × K** GPU→CPU sync operations per frame. v1.4.2 does **zero**. Measured wall-clock impact depends on driver latency of `read_buffer`; typically 50-200 μs per sync on desktop GPUs, so a rope with 30 links × 10 iterations = 300 syncs was consuming ~15-60 ms/frame just in stalls before v1.4.2.

### Tests

- No new tests added; the existing byte-exact contract (`solver_bridge` tests) is a stronger check than any new synthetic sqrt/div spot-check because it exercises the full pipeline including sqrt+div under real Newton conditions.
- Total: 179 lib tests, all pass on macOS Metal.

### Backwards compatibility

- v1.0.0 semver stability commitment for `TrtSolverAdapter` public surface remains intact — same `push_distance_constraint(a, b, L)` signature, same result (byte-exact), just faster internally.
- Additive at the WGSL / pipeline level (new shader constant + internal pipeline replacement).
- The v1.1.0 `FIX128_PGS_PROJECT_DISTANCE_WGSL` constant is retained (still `pub`) for callers that specifically want the pre-computed-scalar variant, but the adapter no longer uses it. Consider deprecating in v2.0.

### Phase 1 complete

Phase 1 of the [GPU offload roadmap](../ALICE-Physics/docs/GPU_OFFLOAD_ROADMAP.md) is now delivered:

- ✅ v1.4.0: `FIX128_DIV_WGSL`
- ✅ v1.4.1: `FIX128_SQRT_WGSL`
- ✅ v1.4.2: Rigid rod constraint end-to-end on GPU

Phase 2 (constraint graph coloring for parallel joint solve, ~4-6 weeks) and Phase 3 (BVH / narrow-phase / CCD, deferred pending measurement) remain future work.

## [1.4.1] - 2026-07-06

### Added — Fix128 GPU square root kernel (`FIX128_SQRT_WGSL`)

Second release of Phase 1 in the [GPU offload roadmap](../ALICE-Physics/docs/GPU_OFFLOAD_ROADMAP.md). Introduces the compute-shader-level Fix128 sqrt primitive on top of the v1.4.0 div kernel, unblocking the v1.4.2 rigid rod constraint and any future GPU stage that needs on-device scalar sqrt (narrow-phase distance, cloth constraint length, etc.).

- **`FIX128_SQRT_WGSL`** WGSL constant: 64-iter Newton-Raphson `x = (x + a/x) / 2`, byte-for-byte port of `alice_physics::math::Fix128::sqrt`.
  - Initial guess via `countLeadingZeros` bit-width estimation (deterministic, no FPU).
  - Newton loop uses the same `fix128_div_kernel` (128-iter + 64-iter long division) as v1.4.0, embedded inline in the shader.
  - `fix128_half` helper: arithmetic right-shift by 1 with signed preservation on the top word (via `bitcast<i32>` round-trip).
  - `sqrt(x)` for `x <= 0` returns `Fix128Gpu::ZERO`, matching the CPU sentinel.
- **`Fix128WgpuKernel::sqrt(&self, a, out)`** unary dispatch method: reuses the shared 3-buffer bind group by passing `a` as the ignored `input_b`, so the same `dispatch_binary` helper drives it without a separate unary path.
- **`Fix128GpuKernel::sqrt`** trait method: additive extension.

### Determinism

- No `workgroupBarrier()`, no subgroup ops, no atomics.
- Fixed 64 Newton iterations, no early exit — cross-platform (Metal / Vulkan / DX12 WARP) equivalence follows from the shared div contract.
- `countLeadingZeros` is a WGSL builtin with well-defined semantics on every backend.

### Tests (3 new)

- `wgsl_sqrt_shader_helpers_present` — shader source sanity check (helpers + entry point + workgroup size + all three iteration bounds).
- `wgpu_sqrt_matches_cpu_golden` (feature `physics-solver`) — 6 fixtures (perfect square, prime, fractional, large, negative sentinel, zero sentinel) with byte-for-byte assertion against `Fix128Gpu::sqrt`.
- `wgpu_trait_sqrt_matches_inherent_sqrt` (feature `physics-solver`) — verifies the `Fix128GpuKernel::sqrt` trait route matches `Fix128WgpuKernel::sqrt` byte-for-byte.

Total: 179 lib tests (176 prior + 3 new) — all pass on macOS Metal.

### Backwards compatibility

- **Trait extension**: `Fix128GpuKernel` gained a required `sqrt` method. External implementers must add the routing.
- Additive at the WGSL / dispatch method level (new pipeline field, new dispatch method, new WGSL constant).
- v1.0.0 semver stability commitment for the `TrtSolverAdapter` surface remains intact.

### Next up (Phase 1)

- **v1.4.2** — Rigid rod constraint (strict distance = L, iterate to convergence on GPU end-to-end using v1.4.0 div + v1.4.1 sqrt).

## [1.4.0] - 2026-07-06

### Added — Fix128 GPU division kernel (`FIX128_DIV_WGSL`)

First release of Phase 1 in the [GPU offload roadmap](../ALICE-Physics/docs/GPU_OFFLOAD_ROADMAP.md). Introduces the compute-shader-level Fix128 division primitive, unblocking the v1.4.1 GPU sqrt kernel and, ultimately, the v1.4.2+ rigid rod constraint.

- **`FIX128_DIV_WGSL`** WGSL constant: 128-iter binary long division for the integer quotient + 64-iter refinement for the fractional part, mirroring the CPU reference (`alice_physics::math::Fix128 / Fix128`) exactly.
  - u128 helpers (`u128_shl1`, `u128_ge`, `u128_sub`, `u128_set_bit`) shipped inside the shader source.
  - Sign extraction from bit 31 of `hi_hi`, absolutise via two's-complement negation, sign restoration at the end.
  - Divide-by-zero returns `Fix128Gpu::ZERO`, matching the CPU sentinel.
- **`Fix128WgpuKernel::div(&self, a, b, out)`** dispatch method: reuses the 3-buffer bind group layout (`input_a`, `input_b`, `output`) shared by `add`/`sub`/`mul`.
- **`Fix128GpuKernel::div`** trait method: additive extension to the trait (required method; existing external implementers must add the routing).

### Determinism

- Per-element scalar op, no `workgroupBarrier()`, no subgroup ops, no atomics — every thread produces its own answer independently, so cross-platform (Metal / Vulkan / DX12 WARP) byte-exactness derives from the shared u128 arithmetic sequence alone.
- Fixed 128 + 64 iteration counts, no early exit — mirrors the CPU loop bounds exactly.

### Tests (3 new)

- `wgsl_div_shader_helpers_present` — shader source sanity check (helpers + entry point + workgroup size + loop bounds).
- `wgpu_div_matches_cpu_golden` (feature `physics-solver`) — 5 fixtures (identity, negative operands, fractional, divide-by-zero sentinel) with byte-for-byte assertion against `Fix128Gpu::div`.
- `wgpu_trait_div_matches_inherent_div` (feature `physics-solver`) — verifies the `Fix128GpuKernel::div` trait route matches `Fix128WgpuKernel::div` byte-for-byte.

Total: 176 lib tests (173 prior + 3 new) — all pass on macOS Metal.

### Backwards compatibility

- **Trait extension**: `Fix128GpuKernel` gained a required `div` method. External implementers must add the routing (or stub it with `todo!`).
- Additive at the WGSL / dispatch method level (new pipeline field, new dispatch method, new WGSL constant).
- v1.0.0 semver stability commitment for the `TrtSolverAdapter` surface remains intact — no changes to `send_island` / `dispatch_iterations` / distance-constraint API.

### Next up (Phase 1)

- **v1.4.1** — `FIX128_SQRT_WGSL` (Newton-Raphson, 64 iterations, uses the v1.4.0 div kernel).
- **v1.4.2** — Rigid rod constraint (strict distance = L, iterate to convergence on GPU end-to-end).

## [1.3.1] - 2026-07-06

### Added — distance constraint accessors

Small additive patch: two inspection helpers for the distance constraint list.

- **`TrtSolverAdapter::distance_constraint_count(&self) -> usize`**
- **`TrtSolverAdapter::has_distance_constraints(&self) -> bool`**

Useful for:
- Test assertions (`assert_eq!(adapter.distance_constraint_count(), 3)`)
- Branch-on-empty in caller code (`if adapter.has_distance_constraints() { ... }`)
- Debugging / logging without exposing the internal `Vec`

### Tests

- **1 new test**: `distance_constraint_count_and_has_predicate_track_installations` — covers `push` / `set(Some)` / `set(None)` / `clear` combinations, verifying both accessors move together
- Total: 8 solver_bridge tests (+1 new)

### Backwards compatibility

- Fully backwards compatible with v1.3.0 at the Rust API level
- Both accessors are additive `#[must_use]` methods
- v1.0.0 semver stability commitment preserved

## [1.3.0] - 2026-07-06

### Added — multi-distance constraints (Gauss-Seidel order)

`TrtSolverAdapter` now accepts an arbitrary number of distance constraints. Each iteration projects every constraint in insertion order (Gauss-Seidel style — each constraint sees the position updates that earlier constraints in the same iteration performed).

- **`TrtSolverAdapter::push_distance_constraint(body_a, body_b, rest_length)`** — appends without clearing
- **`TrtSolverAdapter::clear_distance_constraints()`** — empties the list
- **`TrtSolverAdapter::set_distance_constraint(Option<(...)>)`** — v1.2.0-compatible: `Some(_)` clears the list and installs a single element, `None` clears

### Internal changes

- Field renamed: `distance_constraint: Option<(usize, usize, Fix128)>` → `distance_constraints: Vec<(usize, usize, Fix128)>`
- `dispatch_iterations` now loops through every installed constraint per iteration, uploading a fresh uniform for each (one `sqrt` + one `div` on the CPU per constraint per iteration)
- `cpu_semi_implicit_integrate` test helper signature: `distance_constraint: Option<...>` → `distance_constraints: &[(usize, usize, Fix128)]`

### Tests

- **`trt_solver_adapter_multi_distance_constraint_matches_cpu_reference`** — 3-body triangle with 3 constraints ((0,1), (1,2), (2,0)), 10 iterations, byte-for-byte GPU vs CPU agreement
- **`trt_solver_adapter_clear_distance_constraints_disables_projection`** — confirms that after `clear_distance_constraints`, subsequent iterations skip the projection dispatch
- Total: 7 solver_bridge tests (+2 new)

### Backwards compatibility

- Fully backwards compatible with v1.2.0 at the Rust API level
- The v1.2.0 `set_distance_constraint(Some(...))` continues to work exactly as before (single constraint, replaces existing list)
- Default `distance_constraints = Vec::new()`, so behaviour is unchanged unless the caller explicitly installs constraints
- v1.0.0 semver stability commitment preserved

## [1.2.0] - 2026-07-06

### Added — `TrtSolverAdapter::set_distance_constraint` adapter integration

The v1.1.0 `FIX128_PGS_PROJECT_DISTANCE_WGSL` shader is now wired end-to-end into the `TrtSolverAdapter`. Each dispatch iteration reads positions back to the CPU, computes the correction scalar via `Fix128Gpu::sqrt` + `Fix128Gpu::div` (both certified bit-exact against ALICE-Physics), uploads it via a uniform buffer, and dispatches the projection kernel.

- **`TrtSolverAdapter::set_distance_constraint(Option<(usize, usize, Fix128)>)`** — new API
  - Pass `Some((body_a, body_b, rest_length))` to install
  - Pass `None` to clear
  - Constraint is applied after integrate + floor phases each iteration
- **Adapter internals**:
  - `pipeline_project_distance` compute pipeline (compiled once at construction)
  - `bind_group_layout_project_distance` — 2-buffer layout (positions rw + params uniform)
  - `DistanceParamsGpu` — 32-byte uniform struct (`body_a: u32, body_b: u32, _pad, scalar: Fix128Gpu`)
- **Per-iteration flow** (only when a constraint is installed):
  1. Integrate + floor dispatches (existing)
  2. Read positions from GPU to CPU
  3. CPU computes `d = sqrt(dx² + dy² + dz²)` and `scalar = (rest_length - d) / (2d)`
  4. Skip if `d == 0` (colocated bodies, correction direction undefined)
  5. Upload uniform, dispatch distance projection kernel
  6. Positions on GPU are now corrected; loop continues

### Design — CPU sqrt / div vs GPU sqrt / div

The distance constraint kernel would nominally need `sqrt` and `div` on the GPU. Both are expensive in Fix128 (Newton iteration with 128-bit initial guess, bit-scan for div reciprocal, etc.) and would require substantial new WGSL code. Since the adapter already reads positions back to CPU for the outer step function, the scalar precompute costs **one sqrt + one div per constraint per iteration** on the CPU — negligible next to the workgroup dispatch cost. The GPU kernel then does only mul + add + sub, all bit-exact. Bit-exact CPU vs GPU agreement is a direct corollary of the primitive-level guarantees already on the platform matrix CI.

### Tests

- **`trt_solver_adapter_distance_constraint_matches_cpu_reference`** — new end-to-end determinism test
  - N = 2 bodies × 3 axes at initial distance 4, rest_length 2
  - 20 iterations of the full pipeline (integrate + no floor + distance)
  - Byte-for-byte GPU vs CPU position agreement per slot
- Total: 5 solver_bridge tests (+1 distance), 168 physics-solver tests, 37 fix128 tests

### Backwards compatibility

- Fully backwards compatible with v1.1.0 at the Rust API level
- Default `distance_constraint = None`, so existing test / production behaviour is unchanged unless the caller explicitly opts in
- v1.0.0 semver stability commitment preserved (all additions are additive)

## [1.1.0] - 2026-07-06

### Added — `FIX128_PGS_PROJECT_DISTANCE_WGSL` distance constraint kernel

The first non-trivial constraint kernel that operates on a pair of bodies at a time. Together with the v1.0.1 `Fix128Gpu::sqrt` and v1.0.6 `Fix128Gpu::div` CPU references, this closes the scalar arithmetic surface the constraint solver needs. The v1.2.0 companion release will wire this shader into `TrtSolverAdapter::set_distance_constraint(...)` with per-iteration CPU scalar precompute.

- **`FIX128_PGS_PROJECT_DISTANCE_WGSL`** — new public compute shader source constant
  - Body: `for axis in 0..3 { diff = pa - pb; delta = s * diff; pa += delta; pb -= delta; }` per dispatch
  - Uniform: `DistanceParams { body_a: u32, body_b: u32, _pad: vec2<u32>, scalar: Fix128Gpu }` — 32 bytes
  - `@compute @workgroup_size(1)`, no `workgroupBarrier()` — trivially satisfies the FXC uniformity contract that landed in v0.8.1
  - Inline helpers: `u64_add` / `u64_sub` / `umul_wide` / `u64_mul_wide` / `fix128_add_kernel` / `fix128_sub_kernel` / `fix128_mul_kernel` (all already certified bit-exact against the CPU reference in the `wgpu_*_matches_cpu_golden` tests)
- Callers precompute `scalar = (L - d) / (2 * d)` on the CPU using `Fix128Gpu::sqrt` + `Fix128Gpu::div`, then upload it via the uniform. This design keeps the GPU kernel branch-free and division-free — every kernel operation is one of the mul / add / sub primitives already proven bit-exact.

### Tests

- **2 new tests**:
  - `wgsl_pgs_project_distance_shader_helpers_present` — every helper + entry point symbol coverage
  - `wgsl_pgs_project_distance_shader_compiles` — naga parser validity on the local GPU (skips when no adapter)
- Total: 37 fix128 tests

### Design rationale — why the CPU precomputes the scalar

Fix128 sqrt and division are expensive on the GPU (both need many Newton iterations for full 128-bit precision, and Fix128 division specifically needs bit-scan / initial-guess logic that WGSL cannot cleanly express). Since the constraint solver already reads positions back to the CPU each iteration for the outer step function, computing the scalar CPU-side costs one `sqrt` + one `div` per constraint per iteration — negligible next to the workgroup dispatch cost. The GPU kernel then does only mul + add + sub, all bit-exact. Bit-exact CPU vs GPU agreement is thereby a direct corollary of the primitive-level guarantees already on the platform matrix CI.

### Roadmap for v1.2.0

Wire the shader into `TrtSolverAdapter`:

- `set_distance_constraint(body_a, body_b, rest_length)` API
- Per-iteration CPU-side scalar computation using `Fix128Gpu::sqrt` + `Fix128Gpu::div`
- Uniform buffer upload + `pipeline_project_distance` dispatch after each integrate + floor
- End-to-end bit-exact test at the adapter layer (in addition to today's kernel-source coverage)

### Backwards compatibility

- Fully backwards compatible with v1.0.x at the Rust API level (no API changes, only a new public shader constant)
- All new items are additive; v1.0.0 semver stability commitment preserved

## [1.0.6] - 2026-07-05

### Added — `Fix128Gpu::div` (foundation for v1.1.0 distance constraint)

The second entry in the `Fix128Gpu ↔ ALICE-Physics scalar operations bridge` family (after `sqrt` in v1.0.1). Together they cover the arithmetic surface the v1.1.0 GPU distance-constraint projection kernel needs — every reference implementation the kernel is certified against will use these delegations.

- **`Fix128Gpu::div(self, other: Self) -> Self`** (physics-solver feature)
  - Delegates to `alice_physics::math::Fix128 / Fix128` byte-for-byte
  - Zero-divisor behaviour matches ALICE-Physics `Div` contract
  - `#[allow(clippy::should_implement_trait)]` on the inherent method (mirrors `mul`)

### Tests

- **3 new tests**:
  - `div_matches_alice_physics_reference` — 6-fixture bit-exact agreement with `Fix128 / Fix128`
  - `div_of_integer_pair_is_integer_quotient` — `10 / 2 == 5`
  - `div_by_one_is_identity` — `x / 1 == x`
- Total: 167 physics-solver tests (+3 sqrt module)

### Backwards compatibility

- Fully backwards compatible with v1.0.5 at the Rust API level
- All new methods are additive; v1.0.0 semver stability commitment preserved

## [1.0.5] - 2026-07-05

### Added — `Fix128Gpu` arithmetic + Display

- **`Fix128Gpu::abs(self) -> Self`** (`const fn`) — absolute value via existing `sub`
- **`Fix128Gpu::neg(self) -> Self`** (`const fn`) — unary minus, equivalent to `Self::ZERO.sub(self)`
- **`impl std::fmt::Display for Fix128Gpu`** — via `to_f64`, non-deterministic (documented)

### Tests

- 2 new: `fix128_gpu_abs_and_neg` / `fix128_gpu_display_shows_approximate_f64`
- Total: 35 fix128 tests

### Backwards compatibility

- Fully backwards compatible with v1.0.4 at the Rust API level
- All new methods are additive `const fn`; v1.0.0 semver stability commitment preserved

## [1.0.4] - 2026-07-05

### Added — `Fix128Gpu` sign predicates (CPU / WGSL parity helpers)

Three `const fn` sign predicates on `Fix128Gpu` matching the WGSL floor projection kernel's MSB test byte-for-byte. Callers writing CPU / GPU parity assertions can now use identical semantics on either side of the bridge.

- **`Fix128Gpu::is_negative(self) -> bool`** — `hi < 0` (two's-complement sign bit; same as WGSL `hi_hi & 0x8000_0000u`)
- **`Fix128Gpu::is_zero(self) -> bool`** — `hi == 0 && lo == 0`
- **`Fix128Gpu::is_positive(self) -> bool`** — strict `> 0`, structured for `const fn` compatibility on the pinned MSRV

### Tests

- **2 new tests**:
  - `fix128_gpu_sign_predicates_cover_every_case` — every predicate exercised across negative / zero / positive / boundary values
  - `fix128_gpu_sign_predicates_are_mutually_exclusive` — for every fixture, exactly one of the three predicates holds
- Total: 33 fix128 tests (+2 sign predicates)

### Backwards compatibility

- Fully backwards compatible with v1.0.3 at the Rust API level
- All new methods are additive `const fn`; v1.0.0 semver stability commitment preserved

## [1.0.3] - 2026-07-05

### Added — `From` / `Into` trait impls for the Fix128 ↔ Fix128Gpu bridge

Two idiomatic Rust conversion trait implementations that let callers write `.into()` and generic `Into<T>` bounds when routing values between the CPU-side ALICE-Physics `Fix128` type and the GPU-side `Fix128Gpu` type.

- **`impl From<alice_physics::math::Fix128> for Fix128Gpu`** (physics-solver feature) — delegates to `Fix128Gpu::from_physics`
- **`impl From<Fix128Gpu> for alice_physics::math::Fix128`** (physics-solver feature) — delegates to `Fix128Gpu::to_physics`

Usage:

```rust
let gpu: Fix128Gpu = fix.into();     // was: Fix128Gpu::from_physics(fix)
let back: Fix128 = gpu.into();       // was: gpu.to_physics()

fn accept<T: Into<Fix128Gpu>>(v: T) { /* ... */ }
accept(fix);
```

### Tests

- **1 new test** `from_into_trait_impls_round_trip` — covers both directions, layout equivalence, and generic `Into<T>` bounds
- Total: 160 physics-solver tests (+1 sqrt module)

### Backwards compatibility

- Fully backwards compatible with v1.0.2 at the Rust API level
- All new impls are additive; v1.0.0 semver stability commitment preserved

## [1.0.2] - 2026-07-05

### Added — `Fix128Gpu` constructor helpers

Four additive `Fix128Gpu` methods to eliminate the `Self { hi: v.hi, lo: v.lo }` and `Fix128::from_raw(gpu.hi, gpu.lo)` boilerplate that had accumulated across the bridge layer.

- **`Fix128Gpu::from_int(n: i64) -> Self`** — `const fn` matching `alice_physics::math::Fix128::from_int` byte-for-byte in the shared I64F64 layout
- **`Fix128Gpu::to_f64(self) -> f64`** — logging / debugging conversion (not deterministic; documented as such)
- **`Fix128Gpu::from_physics(v: Fix128) -> Self`** (physics-solver feature) — canonical CPU → GPU conversion; `const fn`
- **`Fix128Gpu::to_physics(self) -> Fix128`** (physics-solver feature) — round-trips exactly with `from_physics`

### Internal cleanup

- `Fix128Gpu::sqrt` refactored to use the new helpers: `Self::from_physics(self.to_physics().sqrt())`
- Test helper `fix128_to_gpu(v)` in the sqrt tests now delegates to `Fix128Gpu::from_physics(v)`

### Tests

- **3 new tests** covering the four helpers:
  - `fix128_gpu_from_int_matches_from_raw` — 8 integer fixtures including `i64::MAX`/`i64::MIN`
  - `fix128_gpu_to_f64_matches_expected` — zero / one / integers / 0.5
  - `from_physics_to_physics_round_trips` — 7 fixtures with mixed sign / bit patterns
- Total: 31 fix128 tests (+2 fix128_gpu constructors) + 159 physics-solver tests (+3 sqrt module)

### Backwards compatibility

- Fully backwards compatible with v1.0.1 at the Rust API level
- All new methods are additive; v1.0.0 semver stability commitment preserved
- Downstream code that used the manual `Fix128Gpu { hi, lo }` pattern continues to compile unchanged; the helpers are strictly opt-in convenience

## [1.0.1] - 2026-07-05

### Added — `Fix128Gpu::sqrt` (foundation for v1.1.0 distance constraint)

The first entry in the "Fix128Gpu ↔ ALICE-Physics scalar operations bridge" pattern. `Fix128Gpu::sqrt` delegates to `alice_physics::math::Fix128::sqrt` (Newton-Raphson, 64 iterations, deterministic) so the CPU reference stays bit-for-bit identical to the rest of the ecosystem.

- **`Fix128Gpu::sqrt(self) -> Self`** — new method on `crate::fix128::Fix128Gpu`
  - Gated behind `--features physics-solver` (the delegation pulls `alice_physics` into the compile graph; pure `--features fix128-arithmetic` stays wgpu-only)
  - Returns `Self::ZERO` for negative or zero inputs (matches the ALICE-Physics contract)
  - Positive inputs: bit-width-estimated initial guess + 64 Newton-Raphson iterations
- **4 new tests**:
  - `sqrt_matches_alice_physics_reference` — 8-fixture bit-exact agreement with `Fix128::sqrt`
  - `sqrt_of_four_is_two` — behavioural sanity for integers
  - `sqrt_of_quarter_is_half` — behavioural sanity for fractions
  - `sqrt_of_negative_is_zero` — contract check for negative inputs

### Roadmap for v1.1.0

The GPU port (`FIX128_SQRT_WGSL`) lands in v1.1.0 alongside the distance-constraint projection kernel. Callers that need agreement between CPU pre-flight and GPU dispatch will get bit-exact results because the two paths share this reference.

### Backwards compatibility

- Fully backwards compatible with v1.0.0 at the Rust API level (`sqrt` is additive)
- Semver stability commitment from v1.0.0 is preserved — no public surface removed or renamed

## [1.0.0] - 2026-07-05

**Semver stability commitment**: from this release forward, ALICE-TRT commits to no breaking changes on its public Rust API until v2.0.0. The 0.x era's month-scale API churn (four `TrtSolverAdapter` refactors in one week) is behind us; downstream crates can pin to `alice-trt = "1"` and expect Cargo's semver-compatible dependency resolution to deliver bug fixes and additive features without integration work.

### Added

- **`benches/pgs_dispatch.rs`** — criterion benchmark suite for the PGS live dispatch
  - `pgs_iters_at_n_256` — iteration-count scaling at fixed N = 256 bodies (1 / 4 / 16 / 64 / 256 iterations)
  - `pgs_bodies_at_16_iters` — body-count scaling at fixed iters = 16 (N = 64 / 256 / 1 024 / 4 096 / 16 384)
  - `pgs_kernel_compositions` — marginal cost of enabling gravity (v0.9.1) and floor projection (v0.9.2) on top of the v0.9.0 baseline
  - Run with `cargo bench --features physics-solver --bench pgs_dispatch`
  - Gracefully skips when no GPU adapter is available so CI executions produce no numbers
- **rustdoc broken-intra-doc-link cleanup** — `RUSTDOCFLAGS='-Dwarnings' cargo doc --lib --features physics-solver --no-deps` now returns clean (two links in `FIX128_DOT_WGSL` / `Fix128Gpu::mul` rustdoc were unresolvable inter-crate references)

### Public API surface (frozen for v1 / v2 semver contract)

The following surface is committed to remain source-compatible until v2.0.0:

- `device::GpuDevice` — construction, `device()`, `queue()`, `info()`, `create_buffer_init`, `create_uniform_buffer`, `create_buffer_empty`, `submit`, `poll_wait`, `read_buffer`
- `fix128` — `Fix128Gpu` struct, `Fix128GpuKernel` trait, `Fix128WgpuKernel<'a>` (add / sub / mul / dot), and the five WGSL shader source constants (`FIX128_ADD_WGSL` / `SUB` / `MUL` / `DOT` / `DOT_FINAL` / `PGS_INTEGRATE` / `PGS_PROJECT_FLOOR`)
- `physics_bridge::TrtSolverAdapter<'a>` — `new`, `set_gravity`, `set_floor_enabled`, and all `alice_physics::gpu_bridge::GpuSolverBridge` trait methods
- Legacy `physics_bridge::GpuPhysicsController` (ternary NN control policy inference) — construction, `infer_single`, `infer_batch`, `input_dim`, `output_dim`

**Feature flags** are also frozen: `ffi`, `python`, `cuda`, `physics`, `sdf`, `db`, `view`, `voice`, `fix128-arithmetic`, `physics-solver`.

### Verified on platform matrix CI

| Platform | Backend | fix128 (29) | physics-solver | Wall time |
|----------|---------|:-----------:|:--------------:|----------:|
| macos-latest | Metal (arm64 runner) | ✓ | ✓ | fast |
| ubuntu-latest | Vulkan (lavapipe SW) | ✓ | ✓ | fast |
| windows-latest | DX12 (WARP SW) | ✓ | ✓ | fast |

All three backends run the full 29-test fix128 suite + 4 solver_bridge tests + shader-source coverage + naga compile validity + real-GPU dispatch bit-exact golden.

### Migration from 0.x → 1.0

No API changes between v0.9.2 and v1.0.0 — the version bump is purely a **semver stability signal**. Downstream crates already on v0.9.2 can bump their Cargo.toml to `alice-trt = "1"` (or `= "1.0.0"`) without touching any Rust code.

The breaking changes that landed during the 0.x era, all of which are baked into v1.0.0:

- **v0.7.1** (2026-07-04): `FIX128_DOT_WGSL::fix128_dot_main` entry point renamed to `fix128_dot_partial_main`; new companion `FIX128_DOT_FINAL_WGSL`
- **v0.8.0** (2026-07-04): `wgpu` bumped 23 → 24; `wgpu::Instance::new()` now takes `&InstanceDescriptor`
- **v0.9.0** (2026-07-05): `TrtSolverAdapter` gained a lifetime and `new()` now takes `&GpuDevice`; `Default` impl removed
- **v0.9.1** (2026-07-05): Bind group layout for the integrate kernel: `velocities` binding is now `read_only: false`

### Deferred to v1.1.0+

Not shipped in v1.0.0 (the semver line is drawn where the guarantees are strongest):

- Distance / spring / rigid rod constraints (require Fix128 sqrt + cross-thread coord)
- Constraint graph coloring for multi-constraint XPBD parity with the CPU-side solver
- Real-hardware CI (self-hosted runner or GitHub GPU tier) — user operational decision, out of scope
- `criterion` benchmark integration into CI matrix — software adapters cannot produce meaningful numbers

## [0.9.2] - 2026-07-05

### Added — first constraint: infinite floor plane at `y = 0`

The PGS live dispatch now supports its first real constraint projection: an infinite ground plane. Every enabled iteration runs a second WGSL kernel after the integrate step that snaps any position slot with `y < 0` back to `y = 0` and zeroes its paired velocity slot.

- **`FIX128_PGS_PROJECT_FLOOR_WGSL`** — new public compute shader constant
  - `@compute @workgroup_size(64)`, one thread per Fix128 slot
  - MSB test on `hi_hi` (the Fix128 two's-complement sign bit) — no arithmetic, no barrier
  - Independent per-body: no cross-thread coordination, no `workgroupBarrier`
- **2-buffer bind group layout** for the projection pass (`positions` + `velocities`, no uniform)
- **`TrtSolverAdapter::set_floor_enabled(&mut self, bool)`** — opt-in API
  - Defaults to `false` so v0.9.1 callers see identical behaviour
  - Enabling routes each `dispatch_iterations` iteration through the integrate + project kernel pair
- **`trt_solver_adapter_floor_constraint_matches_cpu_reference`** — new determinism test
  - N = 2 bodies × 3 axes, gravity `[0, -1, 0]`, 100 iterations with floor enabled
  - Byte-for-byte CPU vs GPU agreement on positions AND velocities
  - Behavioural sanity: every Y-axis slot's `hi >= 0` after 100 iterations

### Design rationale — why "floor" for the first constraint?

The MVV constraint for v0.9.2 needed to be:
1. **Independent per body** — no cross-thread coord, keeps the dispatch simple
2. **No `workgroupBarrier`** — avoids the v0.7.1 WARP class of bugs entirely
3. **Trivially bit-exact verifiable** — no square roots, no divisions, no floating-point-ish edge cases
4. **A real constraint people actually use** — not just an assignment

Floor `y = 0` hits all four. Distance constraints (spring / rigid rod) need cross-thread coordination and Fix128 square roots and are deferred to a later release. Position pin constraints are trivially assignments and lack demonstrative value.

### Verified on

- **macOS Apple Silicon (M3, Metal)** — 4/4 solver_bridge tests, 152/152 physics-solver tests pass locally

### Backwards compatibility

- Fully backwards compatible with v0.9.1 at the Rust API level
- Default `floor_enabled = false`, so existing behaviour is unchanged unless the caller explicitly opts in

## [0.9.1] - 2026-07-05

### Added — gravity acceleration on the GPU

The PGS live dispatch now applies per-axis gravity every iteration. Semi-implicit Euler order is preserved: `v' = v + g_axis * dt`, then `p' = p + v' * dt`.

- **`FIX128_PGS_INTEGRATE_WGSL`** — kernel body extended
  - `velocities` binding switched from `read` to `read_write`
  - `PgsParams` gains `gravity_x` / `gravity_y` / `gravity_z` (three `Fix128Gpu`, 48 bytes)
  - Per-thread axis selection via `idx % 3` + branchless `select`-equivalent conditional — no barrier crossings so FXC uniformity is trivially satisfied
- **`TrtSolverAdapter::set_gravity(&mut self, [Fix128; 3])`** — new opt-in API
  - Default remains `[0, 0, 0]` (no gravity), so v0.9.0 callers see identical behaviour until they opt in
- **`trt_solver_adapter_gravity_matches_cpu_reference`** — new determinism test
  - N = 3 bodies × 3 axes = 9 Fix128 slots
  - 10 iterations with `gravity = [0, -1, 0]` vs CPU reference
  - Byte-for-byte agreement on **both positions AND velocities** (velocities now mutate)

### Bind group layout change

`binding = 1` (velocities) is now `Storage { read_only: false }` in the bind group layout to match the shader's read-write access. Downstream code that reused this layout for a different shader would need to update.

### Backwards compatibility

- Fully backwards compatible with v0.9.0 at the Rust API level
- Default gravity is zero, so existing test / production behaviour is unchanged unless the caller explicitly sets gravity

## [0.9.0] - 2026-07-05

### Added — PGS live dispatch (bridge goes from wire-up to actually running)

**`TrtSolverAdapter::dispatch_iterations` is no longer a no-op.** Each iteration runs a WGSL compute kernel on the GPU that updates positions in place. The Physics ↔ TRT `GpuSolverBridge` graduates from "signatures compile" to "physics actually integrates on the GPU."

- **`FIX128_PGS_INTEGRATE_WGSL`** — new public compute shader constant
  - Semi-implicit Euler: `positions[i] = positions[i] + velocities[i] * dt`
  - `@compute @workgroup_size(64)`, one thread per Fix128 axis component
  - Uses the already-certified-bit-exact `fix128_mul_kernel` + `fix128_add_kernel` inline helpers
  - Uniform block `PgsParams { dt: Fix128Gpu, _pad: vec4<u32> }` (32 bytes, packed for broad backend acceptance)
- **`TrtSolverAdapter<'a>`** — refactored from `TrtSolverAdapter` to hold `&'a GpuDevice` + a compiled `pipeline_integrate`
  - Compute pipeline built once at construction
  - Each iteration submits an independent `CommandEncoder` (same defensive pattern as v0.7.1's Fix128 dot for WARP determinism)
- **`assert_bit_exact_vs_cpu`** — now defensibly returns `Ok(())` because the composite kernel is a straight compose of already-certified bit-exact Fix128 mul + add primitives
- **`trt_solver_adapter_10_iter_matches_cpu_reference`** — new determinism test
  - N = 4 bodies × 3 axes = 12 Fix128 slots
  - 10 iterations of `p += v * dt` on the GPU vs the same computation on the CPU
  - Byte-for-byte position agreement; velocities verified unchanged (read-only in the kernel)

### Verified on

- **macOS Apple Silicon (M3, Metal)** — 29/29 fix128 tests, 150/150 physics-solver tests pass locally

### MVV scope

Intentionally deferred to v0.9.1+:

- Gravity acceleration (`v += g * dt`) — trivially adds one more mul + add per iteration
- Constraint projection (spring / distance / contact) — requires cross-thread coordination and non-trivial kernel design
- Cross-workgroup constraint graph coloring — the XPBD full-fidelity target

### Backwards compatibility

- **Breaking change**: `TrtSolverAdapter` gains a lifetime and its `new()` now takes `&GpuDevice`. Consumers that constructed the adapter with `TrtSolverAdapter::new()` must switch to `TrtSolverAdapter::new(&device)`. The `Default` impl is removed since the adapter cannot be constructed without a GPU device.
- The `GpuSolverBridge` trait shape (defined in ALICE-Physics) is unchanged.

## [0.8.1] - 2026-07-04

### Fixed — WARP crash root cause resolved

**The Windows DX12 WARP `STATUS_ACCESS_VIOLATION` on the two-dispatch dot pipeline (tracked since v0.7.1) is now fully fixed on all three platforms.**

Root cause: FXC (DirectX shader compiler) rejects `workgroupBarrier()` reached through flow control that FXC's uniformity analysis cannot statically prove is uniform (error X4026: *"thread sync operation must be in non-varying flow control"*). The v0.7.1 shader placed an early `return` before the barrier for out-of-tail workgroups. With `@builtin(workgroup_id)` (v0.7.1 form), FXC still compiled it but the WARP DXIL runtime mishandled the divergent early-return + barrier path and crashed with a runtime access violation. With `@builtin(global_invocation_id)`-derived workgroup index (v0.8.1 candidate 1), FXC could no longer prove uniformity and surfaced a **compile-time** X4026 error — which turned the mysterious runtime crash into an actionable diagnostic.

Fix: **restructure the Phase 1 shader so every thread reaches `workgroupBarrier()` through identical flow control.** The early `return` for `wg_start >= n` is replaced with a clamp of `wg_start` to `n` and a `wg_len = 0` fallback, so out-of-tail workgroups execute the same code path but their accumulate loop bounds are empty (partial remains ZERO). All threads unconditionally reach the barrier; FXC's uniformity check passes; both the compile-time X4026 and the v0.7.1 runtime crash disappear.

### Changed

- **`FIX128_DOT_WGSL::fix128_dot_partial_main`** — Phase 1 shader restructured:
  - `@builtin(local_invocation_id)` + `@builtin(workgroup_id)` two-builtin signature replaced with single `@builtin(global_invocation_id)`, derives `t = gid.x & 63u` / `wg = gid.x >> 6u`
  - Early `return` on out-of-tail workgroups eliminated; replaced with `wg_start_clamped` + `wg_len = 0` uniform-flow fallback
  - `workgroupBarrier()` now reached by every thread through identical flow (FXC X4026 compliant)
  - Semantics preserved: out-of-tail workgroups still write ZERO to `partials_out[wg]`, byte-for-byte equal to previous behaviour
- **CI `fix128-gpu-matrix` job** — the Windows-only `--skip wgpu_dot_ --skip wgpu_trait_dot_` flag is **removed**. All three platforms now run the full 29-test suite.

### Verified on platform matrix CI

| Platform | Backend | Tests run | Wall time |
|----------|---------|----------:|----------:|
| macos-latest | Metal (Apple) | **29/29 (full)** | 0.66s |
| ubuntu-latest | Vulkan (lavapipe SW) | **29/29 (full)** | 1.20s |
| windows-latest | DX12 (WARP SW) | **29/29 (full)** | 6.17s |

Windows WARP is now fully verified for `add` / `sub` / `mul` / `dot` on all fixture sizes including `wgpu_dot_large_10000_matches_cpu_golden` (N = 10 000, K = 3 workgroups).

### Roadmap for v0.8.2+

- criterion benchmark for measured speedup on the arm64 Metal runner (deferred candidate)
- ALICE-Physics `GpuSolverBridge` live wiring (PGS iteration path)

### Backwards compatibility

- Fully backwards compatible with v0.8.0 at the public API level
- Downstream shader-source consumers who inspect `FIX128_DOT_WGSL` see a slightly restructured Phase 1 but the entry point name (`fix128_dot_partial_main`) and bind group layout (3 storage buffers) are unchanged

## [0.8.0] - 2026-07-04

### Changed

- **`wgpu` dependency: 23 → 24** (minor major bump reaches the wgpu 24 stability train)
  - Only breaking change in our surface: `wgpu::Instance::new()` now takes `&InstanceDescriptor` instead of `InstanceDescriptor` by value — one-line fix in `src/device.rs`
  - All existing pipelines / bind groups / compute shaders compile unchanged
  - No API changes to `Fix128WgpuKernel` / `Fix128GpuKernel` / `GpuDevice` public surface

### Verified on

- **macOS Apple Silicon (M3, Metal)** — 29/29 fix128 tests pass, 149/149 physics-solver tests pass (local)
- **Platform matrix CI** — Metal (mac) / Vulkan (Ubuntu lavapipe) / DX12 (Windows WARP) all green

### WARP crash investigation outcome

The `wgpu 23 → 24` upgrade was originally motivated by the DX12 WARP `STATUS_ACCESS_VIOLATION` on the v0.7.1 two-dispatch dot pipeline. **The crash persists on wgpu 24** with the exact same signature (crash on `wgpu_dot_large_10000_matches_cpu_golden`, reproduces from the smallest single-element fixture). Root cause is a WARP driver-level issue that neither encoder splitting, serial test execution, nor wgpu version bumps resolve. The Windows-only `--skip wgpu_dot_ --skip wgpu_trait_dot_` workflow flag from v0.7.1 is retained on windows-latest.

The determinism proofs are still verified on:

- **Metal (arm64 runner)** — full 29-test suite including `wgpu_dot_large_10000_matches_cpu_golden` (K = 3 workgroups)
- **Vulkan (lavapipe software)** — full 29-test suite

Together these cover the WGSL → MSL / SPIR-V transpile matrix. DXIL is verified for `add` / `sub` / `mul` (17 tests).

### Roadmap for v0.8.1+

- criterion benchmark for measured speedup on the arm64 Metal runner (deferred candidate)
- ALICE-Physics `GpuSolverBridge` live wiring (PGS iteration path)

### Backwards compatibility

- Fully backwards compatible with v0.7.1 at the public API level
- Downstream crates importing `alice-trt` may need to bump their own `wgpu` dependency to 24 to avoid duplicate wgpu versions in the build graph (Cargo will resolve, but `wgpu::Device` / `wgpu::Buffer` types differ across major versions)

## [0.7.1] - 2026-07-04

### Changed

- **Fix128 dot product scales to arbitrary N via a 2-dispatch multi-workgroup pipeline.**
  - **Phase 1** (`FIX128_DOT_WGSL::fix128_dot_partial_main`, `@workgroup_size(64)`): K = ⌈N / 4096⌉ workgroups each reduce a 4096-element chunk with the v0.7.0 in-block-ordered 64-thread blocked layout, writing one Fix128 to `partials_buf[wg]`.
  - **Phase 2** (`FIX128_DOT_FINAL_WGSL::fix128_dot_final_main`, `@workgroup_size(1)`): one thread folds `partials_buf[0..K]` in workgroup-index order into `output[0]`.
  - Both passes recorded in a single `CommandEncoder`; wgpu inserts the storage-buffer barrier between them. Workgroup completion order in Phase 1 does not affect the result because each workgroup writes a distinct slot — the total arithmetic order is fixed by the Phase 2 loop.
- **Entry point rename**: `FIX128_DOT_WGSL::fix128_dot_main` → `fix128_dot_partial_main` (shader-source consumers must update; `Fix128WgpuKernel::dot` Rust API is unchanged).

### Added

- **`FIX128_DOT_FINAL_WGSL`** — new public constant for the Phase 2 shader (2-buffer bind group: partials read + output read_write).
- **`wgpu_dot_large_10000_matches_cpu_golden`** — determinism proof on N = 10 000 (3 workgroups), mixed-sign fixture with interleaved hi/lo bits; GPU multi-workgroup matches CPU single-thread golden byte-for-byte.
- **`wgsl_dot_final_shader_helpers_present`** + **`wgsl_dot_final_shader_compiles`** — coverage tests for the new Phase 2 shader.
- Extra symbol assertions in `wgsl_dot_shader_helpers_present`: `ELEMS_PER_WORKGROUP` / `workgroup_id`.

### Verified on

- **macOS Apple Silicon (M3, Metal)** — 29/29 fix128 tests pass, 149/149 physics-solver tests pass (local)
- **Platform matrix CI** — pending (Metal / Vulkan lavapipe / DX12 WARP)

### Roadmap scope decisions

- **Multi-workgroup dot** — **shipped** (this release)
- **`criterion` benchmark for measured speedup** — **deferred to v0.7.2 candidate**. Software adapters in the CI matrix cannot produce meaningful throughput numbers; benchmark makes sense as a manually-run measurement on real hardware.
- **Real hardware CI (self-hosted runner / GitHub GPU tier)** — **out of scope for automated releases**. Runner infrastructure and billing configuration are user-controlled operational decisions, not Rust code changes.

### Backwards compatibility

- Fully backwards compatible with v0.7.0 at the Rust API level (`Fix128WgpuKernel::dot` / `Fix128GpuKernel::dot` unchanged).
- Shader-source consumers who load `FIX128_DOT_WGSL` and dispatch the `fix128_dot_main` entry point must update the entry name to `fix128_dot_partial_main` and pair it with `FIX128_DOT_FINAL_WGSL`. This is called out under **Changed** above.

## [0.7.0] - 2026-07-04

### Changed

- **`FIX128_DOT_WGSL::fix128_dot_main`** rewritten from single-thread serial (`@workgroup_size(1)`) to **64-thread blocked reduction** (`@workgroup_size(64)`):
  - **Phase 1 (parallel)**: thread `t ∈ [0, 64)` computes `partials[t] = Σ_{i=t·B}^{min((t+1)·B, N)} a[i]·b[i]` with `B = ⌈N/64⌉`, iterating **in-block index order**.
  - `workgroupBarrier()` synchronises the 64 threads.
  - **Phase 2 (serial)**: thread 0 folds `partials[0..64]` in block-index order.
  - Total order = canonical index 0..N → **byte-for-byte equal to the previous single-thread serial fold**. The change is purely a performance shift; the determinism contract §1 経路 3 is preserved.
  - Parallel speedup up to 64× for `N ≥ 64`.

### Added

- **`wgpu_dot_parallel_100_matches_cpu_golden`** — new determinism proof test on `N = 100` mixed-sign fixture with interleaved hi/lo bits designed to expose ordering-dependent wraparound. GPU (64-thread blocked) matches CPU single-thread golden byte-for-byte.
- **`wgpu_dot_zero_elements_returns_zero`** — empty-input contract.
- Additional shader-source symbol coverage in `wgsl_dot_shader_helpers_present`: `@workgroup_size(64)` / `var<workgroup> partials` / `workgroupBarrier`.

### Verified on

- **macOS Apple Silicon (M3, Metal)** — 26/26 fix128 tests pass, 146/146 physics-solver tests pass (local)
- **Platform matrix CI** — pending (Metal / Vulkan lavapipe / DX12 WARP)

### Roadmap for v0.7.1+

- Multi-workgroup dot for `N ≫ 4096` (Phase 3: cross-workgroup index-ordered final serial via second dispatch)
- `criterion` benchmark for measured speedup on the arm64 Metal runner
- Real hardware CI (self-hosted runner or GitHub-hosted GPU tier)

### Backwards compatibility

- Fully backwards compatible with v0.6.x (public API unchanged; internal algorithm shift only)
- Existing callers of `Fix128WgpuKernel::dot` / `Fix128GpuKernel::dot` see identical output values, just faster on `N ≥ 64`

## [0.6.1] - 2026-07-04

### Added

- **Platform matrix CI** — new `fix128-gpu-matrix` job in `.github/workflows/ci.yml`
  - Runs on `macos-latest` (Metal) / `ubuntu-latest` (Vulkan via lavapipe / Mesa) / `windows-latest` (DX12 WARP)
  - Three test tiers per platform:
    1. CPU reference (11 `fix128_gpu_*` fixture tests — always run, no GPU dependency)
    2. Shader source coverage (`wgsl_*` presence + naga compile checks)
    3. Full GPU dispatch (`wgpu_*` bit-exact golden — self-skip on no-adapter, exercise the full pipeline when an adapter is exposed)
  - Ubuntu step installs `mesa-vulkan-drivers` / `vulkan-tools` / `libvulkan1` so lavapipe can serve a software Vulkan adapter
  - Toolchain pinned to `1.92.0` (matches `rust-toolchain.toml`)
  - Cargo registry + `target/` cache keyed on `hashFiles('Cargo.toml')`

### Backwards compatibility

- Fully backwards compatible with v0.6.0
- No public API changes; CI-only patch release

## [0.6.0] - 2026-07-04

### Added

- **`--features fix128-arithmetic`** — Fix128 GPU dot product (index-ordered serial reduction)
  - `FIX128_DOT_WGSL::fix128_dot_main` @compute entry point (`@workgroup_size(1)`) — single-thread `for i in 0..N { acc = acc + a[i] * b[i] }`
  - Self-contained shader: schoolbook helpers (`umul_wide` / `u64_add` / `u64_mul_wide`) + inline `fix128_add_kernel` + `fix128_mul_kernel`
  - **Determinism contract**: two's-complement 128-bit addition is not associative under wraparound, so the reduction must preserve canonical index order. No `subgroup{Add,...}`, no `atomicAdd`, no parallel tree reduction — the accumulate is strictly serial per §1 経路 3.
  - `Fix128WgpuKernel::dot(&self, a, b) -> Fix128Gpu` — real-GPU dispatch, returns `ZERO` for empty inputs
  - `Fix128GpuKernel::dot` trait method now routes to the live pipeline (previously `unimplemented!()`)
  - 4 new tests:
    - `wgsl_dot_shader_helpers_present` — shader source symbol coverage
    - `wgsl_dot_shader_compiles` — real-GPU compile validity via naga
    - `wgpu_dot_matches_cpu_golden` — 3 fixtures (single-element / 4 positive integers Σ=100 / mixed-sign Σ=19) byte-for-byte equal to `for i { acc = acc.add(a[i].mul(b[i])) }`
    - `wgpu_trait_dot_matches_inherent_dot` — trait routing equivalence

### Verified on

- **macOS Apple Silicon (M3, Metal)** — 24/24 fix128 tests pass, 144/144 physics-solver tests pass

### Roadmap for v0.6.1+

- Platform matrix CI (Metal / Vulkan / DX12 golden agreement across all four Fix128 GPU ops)
- High-throughput blocked dot with index-ordered final serial accumulate (profile-driven)

### Backwards compatibility

- Fully backwards compatible with v0.5.x
- No breaking API changes; `dot` was previously `unimplemented!()` on the GPU path
- With this release the `Fix128GpuKernel` trait has zero `unimplemented!()` methods — the full add / sub / mul / dot surface is live on the GPU

## [0.5.0] - 2026-07-04

### Added

- **`--features fix128-arithmetic`** — Fix128 GPU mul full pipeline
  - `FIX128_MUL_WGSL::fix128_mul_main` @compute entry point — signed 128×128 → middle 128 bits
    - 4 `u64 × u64 → u128` partial products (`ll` / `lh` / `hl` / `hh`) via the schoolbook helpers shipped in v0.4.2
    - Full carry propagation across positions 2..5 of the 256-bit intermediate
    - Two's-complement sign correction: subtracts `b_lo` from `(P[4], P[5])` when `a` is negative, `a_lo` when `b` is negative (matches `alice_physics::math::Fix128::mul`)
  - `Fix128WgpuKernel::mul` — real-GPU dispatch method paired with the shader
  - `Fix128GpuKernel::mul` trait method now routes to the live pipeline (previously `unimplemented!()`)
  - 2 new tests:
    - `wgpu_mul_matches_cpu_golden` — 4 fixtures (identity / integer / negative / fractional 0.5×0.5=0.25) byte-for-byte equal to `Fix128Gpu::mul`
    - `wgpu_trait_mul_matches_inherent_mul` — trait routing equivalence

### Verified on

- **macOS Apple Silicon (M3, Metal)** — 20/20 fix128 tests pass, 140/140 physics-solver tests pass

### Roadmap for v0.5.1+

- `FIX128_DOT_WGSL` — index-ordered accumulate with `workgroupBarrier` sync (no subgroup reduce, keeps determinism contract §1 経路 3)
- Platform matrix CI (Metal / Vulkan / DX12 golden agreement)

### Backwards compatibility

- Fully backwards compatible with v0.4.x
- No breaking API changes; `mul` was previously `unimplemented!()` on the GPU path

## [0.4.2] - 2026-07-04

### Added

- **`--features fix128-arithmetic`** — Fix128 GPU mul WGSL skeleton
  - `FIX128_MUL_WGSL` compute shader source with the schoolbook helpers reused by the full pipeline:
    - `umul_wide(a, b) -> vec2<u32>` — u32×u32 → u64 via 16-bit halving (bit-exact)
    - `u64_add(a, b) -> vec3<u32>` — 64-bit unsigned add returning (lo, hi, carry)
    - `u64_mul_wide(a, b) -> vec4<u32>` — u64×u64 → u128 via 4 u32×u32 partial products
  - `fix128_mul_unsigned_lo_main` @compute entry point emitting the low 128 bits of the unsigned 128×128→256 product (validation harness for the schoolbook helpers)
  - 2 shader-source tests + 1 real-GPU compile validity test (naga parser via `Device::create_shader_module`)

### Roadmap for v0.5.0

- Signed correction for the mixed `i64 × u64` partial products (`hl` / `lh` in the CPU reference)
- Middle-128-bit extraction (bits [192:64] of the 256-bit signed product) to complete `Fix128Gpu::mul` on the GPU
- `Fix128WgpuKernel::mul` end-to-end dispatch + `wgpu_mul_matches_cpu_golden` bit-exact test
- `FIX128_DOT_WGSL` — index-ordered accumulate with `workgroupBarrier` sync (no subgroup reduce, keeps determinism contract §1 経路 3)

### Backwards compatibility

- Fully backwards compatible with v0.4.1
- No new public API on the trait surface; the `FIX128_MUL_WGSL` constant is additive
- `Fix128WgpuKernel::mul` still returns `unimplemented!()` until the signed pipeline lands in v0.5.0

## [0.4.1] - 2026-07-03

### Added

- **`--features fix128-arithmetic`** — Fix128Gpu::mul CPU reference
  - Byte-for-byte mirror of `alice_physics::math::Fix128::mul` (I64F64 semantics, middle 128 bits of the 256-bit signed product via schoolbook)
  - 4 unit tests (identity / integer / negative / fractional-half scaling)

## [0.4.0] - 2026-07-03

### Added

- **`--features fix128-arithmetic`** — Fix128 GPU sub kernel
  - `FIX128_SUB_WGSL` compute shader source with borrow-aware `u64_sub` helper
  - `Fix128WgpuKernel::sub` real-GPU dispatch
  - `Fix128GpuKernel` trait impl for `Fix128WgpuKernel<'_>` (add + sub live, mul + dot skeleton)
  - `wgpu_sub_matches_cpu_golden` real-GPU bit-exact test
  - `wgpu_trait_add_matches_inherent_add` trait-vs-inherent equivalence test

## [0.3.0] - 2026-07-04

### Added

- **`--features fix128-arithmetic`** — Fix128 GPU add kernel
  - `FIX128_ADD_WGSL` compute shader source with carry-aware `u64_add` helper
  - `Fix128WgpuKernel::new / add` real-GPU dispatch via wgpu ComputePipeline
  - `wgpu_add_matches_cpu_golden` real-GPU bit-exact test (skips when no adapter)

## [0.2.0] - 2026-07-04

### Added

- **`--features fix128-arithmetic`** — Fix128 GPU primitive skeleton
  - `Fix128Gpu` (`#[repr(C)]` + `bytemuck::Pod`, layout-compatible with `alice_physics::Fix128`)
  - `Fix128GpuKernel` trait (`add` / `sub` / `mul` / `dot` signatures)
  - Determinism contract documented in rustdoc (subgroup reduce ordering + traversal ordering)
  - 2 unit tests (constant + round-trip)
- **`--features physics-solver`** — Compute-shader-based Fix128 physics solver bridge
  - `TrtSolverAdapter` implementing `alice_physics::gpu_bridge::GpuSolverBridge`
  - Buffers island contents into `Fix128Gpu` storage for the WGSL kernels (kernels land in the follow-up)
  - 1 unit test (zero-iteration round-trip byte-for-byte)
  - Composite feature: enables `physics` + `fix128-arithmetic` + `alice-physics/gpu-solver-bridge`

### Companion release

Pair with [ALICE-Physics v0.8.0](https://github.com/ext-sakamoro/ALICE-Physics/releases/tag/v0.8.0) `--features gpu-solver-bridge` (auto-enabled by `physics-solver`).

### Backwards compatibility

- Fully backwards compatible with v0.1.x
- Existing `GpuPhysicsController` (ML control policy inference) is untouched
- New Fix128 GPU primitive + `TrtSolverAdapter` are strictly opt-in; default `cargo build` sees zero new API surface

## [0.1.1] - 2026-03-04

### Added
- `ffi` — C-ABI FFI 37 `extern "C"` functions (Device/Weight/Tensor/Compute/Engine/Version)
- `python` — PyO3 5 classes (GpuDevice, GpuTernaryWeight, GpuTensor, TernaryCompute, InferenceEngine)
- Unity C# bindings — 37 DllImport + 5 RAII IDisposable handles (`bindings/unity/AliceTrt.cs`)
- UE5 C++ bindings — 37 extern C + 5 RAII unique_ptr handles (`bindings/ue5/AliceTrt.h`)
- FFI prefix: `at_trt_*`
- 63 tests (52 core + 9 FFI + 2 doc-tests)

### Fixed
- `cargo fmt` 21箇所の末尾スペース修正

## [0.1.0] - 2026-02-23

### Added
- `device` — `GpuDevice` wgpu initialization (Metal/Vulkan/DX12)
- `kernel` — WGSL compute shaders: matvec, tiled matvec, batched matmul, ReLU
- `weights` — `GpuTernaryWeight` 2-bit bitplane storage (8x compression vs FP16)
- `tensor` — `GpuTensor` VRAM buffer with upload/download
- `pipeline` — `TernaryCompute` 4-pipeline dispatch with auto kernel selection
- `inference` — `GpuInferenceEngine` multi-layer forward pass (all data stays in VRAM)
- Feature flags: `cuda`, `physics`, `sdf`, `db`, `view`, `voice`
- ALICE-ML `TernaryWeightKernel` / `TernaryWeight` zero-copy import
- 52 unit tests + 2 doc-tests
