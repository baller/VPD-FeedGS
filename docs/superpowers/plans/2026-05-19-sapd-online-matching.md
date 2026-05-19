# SAPD Online Matching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace SAPD cache lookup with per-forward SuperPoint + LightGlue matching, keep the existing geometric gate and no-fallback behavior, and surface match counts/timing in logs and visualizations.

**Architecture:** Add a small online matcher wrapper around the local LightGlue source, then let `SAPDPipeline` call it every forward pass. Keep triangulation and affine calibration unchanged, but extend the pipeline result with timing and count metrics so training can log what happened at each stage. The training loop continues to consume `d_pseudo_l/r` directly, while `anchor_depth` and anchor-based Chamfer only activate when sparse anchors survive the geometric checks.

**Tech Stack:** PyTorch, OpenCV, LightGlue `SuperPoint` + `LightGlue`, pytest.

---

### Task 1: Write failing tests for online matching and SAPD metrics

**Files:**
- Modify: `tests/test_sapd_matcher.py`
- Modify: `tests/test_sapd_pipeline.py`

- [ ] **Step 1: Write the failing test**

```python
def test_online_matcher_returns_matches_and_timing(monkeypatch):
    ...
```

```python
def test_sapd_pipeline_reports_match_and_triangulation_metrics(monkeypatch):
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sapd_matcher.py tests/test_sapd_pipeline.py -v`
Expected: FAIL because the online matcher and metric fields do not exist yet.

- [ ] **Step 3: Write minimal implementation**

No production code yet; keep this task red until Task 2 starts.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sapd_matcher.py tests/test_sapd_pipeline.py -v`
Expected: PASS after Tasks 2-4 land.

### Task 2: Implement SuperPoint + LightGlue online matcher

**Files:**
- Modify: `src/saw_splat/sapd/matcher.py`
- Create: `src/saw_splat/sapd/online_matcher.py`

- [ ] **Step 1: Implement a matcher wrapper**

```python
class OnlineSparseMatcher:
    def match(self, image0, image1) -> dict:
        ...
```

- [ ] **Step 2: Include counts and timing**

Return `raw_kp_l`, `raw_kp_r`, `match_count`, `keypoint_count_l`, `keypoint_count_r`, `match_ms`.

- [ ] **Step 3: Use the local LightGlue source**

Import `SuperPoint`, `LightGlue`, and `match_pair` from `/data/sifang/GPS_plus/LightGlue`.

- [ ] **Step 4: Run matcher tests**

Run: `pytest tests/test_sapd_matcher.py -v`
Expected: PASS.

### Task 3: Wire online matching into SAPDPipeline

**Files:**
- Modify: `src/saw_splat/sapd/pipeline.py`
- Modify: `src/train.py`
- Modify: `src/vpd_feedgs/model.py`

- [ ] **Step 1: Call online matcher every forward pass**
- [ ] **Step 2: Preserve triangulation and affine calibration**
- [ ] **Step 3: Remove cache-root dependency from the hot path**
- [ ] **Step 4: Emit timing/count metrics into `data["sapd"]`**
- [ ] **Step 5: Log the new SAPD metrics in training**

### Task 4: Update visual validation and config

**Files:**
- Modify: `config/vpd_feedgs.yaml`
- Modify: `scripts/validate_module_07_sapd_pipeline_real.py`
- Modify: `scripts/validate_module_08_bgl_real.py`
- Modify: `scripts/validate_module_09_bgl_head_real.py`

- [ ] **Step 1: Make the config reflect online matching**
- [ ] **Step 2: Show match count and timing in the visual artifacts**
- [ ] **Step 3: Verify the visuals still render**

### Task 5: Verify the full path

**Files:**
- None

- [ ] **Step 1: Run the focused pytest set**
- [ ] **Step 2: Run a smoke validation script on one sample**
- [ ] **Step 3: Record the exact match statistics and timing**

