
import random

import config as CFG


# ---------------------------------------------------------------------------
# Rule table -> 0-indexed, validated
# ---------------------------------------------------------------------------
def rules_for(target=None):
    """Normalised 0-indexed rule set for `target`, or None if none is defined."""
    t = target or CFG.TARGET
    raw = getattr(CFG, 'SPLIT_RULES', {}).get(t)
    if raw is None:
        return None

    n_cls = CFG.DATASETS[t]['classes']

    def z(one_indexed):
        """1-indexed GT label -> 0-indexed runner id, with a range check."""
        if not 1 <= one_indexed <= n_cls:
            raise ValueError(
                f"SPLIT_RULES['{t}']: class id {one_indexed} outside 1..{n_cls}. "
                f"Ids in SPLIT_RULES are 1-indexed GT labels, not runner ids.")
        return one_indexed - 1

    meta = {z(k): dict(name=v[0], n=int(v[1])) for k, v in raw['class_meta'].items()}
    if len(meta) != n_cls:
        raise ValueError(f"SPLIT_RULES['{t}']: class_meta has {len(meta)} entries, "
                         f"config.DATASETS['{t}']['classes'] is {n_cls}")

    fams = []
    for f in raw['families']:
        members = {z(c) for c in f['members']}
        if not 1 <= f['max_r'] < len(members):
            raise ValueError(
                f"family '{f['name']}': max_r={f['max_r']} must be in "
                f"1..{len(members) - 1}. max_r >= |members| is not a constraint; "
                f"max_r = 0 forbids the family from R entirely, which is not "
                f"what Rules 1/4 ask for.")
        min_r = int(f.get('min_r', 0))
        if not 0 <= min_r <= f['max_r']:
            raise ValueError(f"family '{f['name']}': min_r={min_r} must be in "
                             f"0..max_r={f['max_r']}")
        fams.append(dict(name=f['name'], members=members, max_r=int(f['max_r']),
                         min_r=min_r))

    seen = set()
    for f in fams:
        if f['members'] & seen:
            raise ValueError(f"class {sorted(f['members'] & seen)} appears in two "
                             f"families; the repair order would be ambiguous")
        seen |= f['members']

    partition = bool(raw.get('groups_partition_classes', False))
    if partition and seen != set(range(n_cls)):
        raise ValueError(
            f"SPLIT_RULES['{t}']: groups_partition_classes=True but the groups "
            f"miss classes {sorted(c + 1 for c in set(range(n_cls)) - seen)} "
            f"(1-indexed)")

    # Feasibility of the count bounds against the fixed |R|, checked once
    # here rather than discovered as a repair failure on some later seed.
    r_task = CFG.DATASETS[t]['r_task']
    lo = sum(f['min_r'] for f in fams)
    hi = sum(f['max_r'] for f in fams) + (0 if partition else n_cls - len(seen))
    if not lo <= r_task <= hi:
        raise ValueError(f"SPLIT_RULES['{t}']: family bounds allow |R| in "
                         f"{lo}..{hi}, but r_task = {r_task}")

    order = raw.get('demote_order', 'smallest')
    if order not in ('smallest', 'random'):
        raise ValueError(f"SPLIT_RULES['{t}']: demote_order must be 'smallest' "
                         f"or 'random', got {order!r}")

    return dict(
        target=t,
        meta=meta,
        families=fams,
        partition=partition,
        min_r_samples=int(raw['min_r_samples']),
        force_ir={z(c) for c in raw['borderline_force_ir']},
        demote_order=order,
    )


def name_of(cls0, rules):
    """Human-readable '12:Lettuce_romaine_5wk (1927 px)' for logs."""
    if rules is None or cls0 not in rules['meta']:
        return str(cls0)
    m = rules['meta'][cls0]
    return f"{cls0 + 1}:{m['name']} ({m['n']} px)"


# ---------------------------------------------------------------------------
# Rule 2 -- eligibility of a single class for the zero-shot set
# ---------------------------------------------------------------------------
def _r_eligible(cls0, rules):
    """(bool, reason). Rule 2: size floor plus the explicit override list."""
    if cls0 in rules['force_ir']:
        return False, 'borderline, forced to IR'
    n = rules['meta'][cls0]['n']
    if n < rules['min_r_samples']:
        return False, f'{n} px < floor {rules["min_r_samples"]}'
    return True, ''


# ---------------------------------------------------------------------------
# Validation -- ordered checklist
# ---------------------------------------------------------------------------
def _bound_text(f):
    if f['min_r'] == f['max_r']:
        return f"exactly {f['max_r']}"
    if f['min_r'] == 0:
        return f"at most {f['max_r']}"
    return f"{f['min_r']}..{f['max_r']}"


def checklist(ir_list, r_list, target=None, ir_task=None, r_task=None):
    """
    Every check a split must pass, in a fixed order, as a list of
    (step, description, passed, detail). validate_split() is built on this,
    and preflight prints it, so the log and the assertion cannot disagree.

      Step 1   R | IR covers every class; no class missing, none duplicated
      Step 2   R & IR is empty
      Step 3   |R| == r_task                (|IR| == ir_task is checked with it)
      Step 4+  one step per family, in config order: its |R & family| bound
               (KSC: Step 4 Family A = 1, Step 5 Family B = 1, Step 6 free = 3)
      Rule 2   size floor / forced-IR list  (only when the target defines one)
    """
    t = target or CFG.TARGET
    d = CFG.DATASETS[t]
    ir_task = d['ir_task'] if ir_task is None else ir_task
    r_task = d['r_task'] if r_task is None else r_task
    ir, r = list(ir_list), list(r_list)
    allc = set(range(d['classes']))
    out = []

    # Step 1
    missing = sorted(allc - (set(ir) | set(r)))
    extra = sorted((set(ir) | set(r)) - allc)
    dup = sorted({c for c in ir if ir.count(c) > 1} | {c for c in r if r.count(c) > 1})
    ok1 = not missing and not extra and not dup
    out.append(('Step 1', f'R | IR == all {d["classes"]} classes', ok1,
                'ok' if ok1 else
                f'missing {[c + 1 for c in missing]} extra {[c + 1 for c in extra]} '
                f'duplicated {[c + 1 for c in dup]} (1-indexed)'))
    # Step 2
    both = sorted(set(ir) & set(r))
    out.append(('Step 2', 'R & IR == {}', not both,
                'ok' if not both else f'overlap {[c + 1 for c in both]} (1-indexed)'))
    # Step 3
    ok3 = len(r) == r_task and len(ir) == ir_task
    out.append(('Step 3', f'|R| == {r_task} (and |IR| == {ir_task})', ok3,
                f'|R| = {len(r)}, |IR| = {len(ir)}'))

    rules = rules_for(t)
    if rules is None:
        return out

    rset = set(r)
    for k, f in enumerate(rules['families']):
        inr = sorted(f['members'] & rset)
        ok = f['min_r'] <= len(inr) <= f['max_r']
        out.append((f'Step {4 + k}',
                    f"|R & {f['name']}| {_bound_text(f)}", ok,
                    f"|R & {f['name']}| = {len(inr)} {[c + 1 for c in inr]}"
                    + ('' if ok else
                       f" -- members {sorted(c + 1 for c in f['members'])}")))

    if rules['min_r_samples'] > 0 or rules['force_ir']:
        why = [f'{name_of(c, rules)}: {_r_eligible(c, rules)[1]}'
               for c in sorted(rset) if not _r_eligible(c, rules)[0]]
        out.append(('Rule 2', f"R classes >= {rules['min_r_samples']} px, "
                              f"none forced to IR", not why,
                    'ok' if not why else '; '.join(why)))
    return out


def validate_split(ir_list, r_list, target=None, ir_task=None, r_task=None,
                   strict=True):
    """
    Check a candidate split against every step of checklist(). Returns the
    list of violation strings; raises AssertionError if `strict` and the list
    is non-empty.

    Call this as an assertion at the top of any script that trains, so a bad
    split fails in seconds rather than after a night of compute.
    """
    bad = [f'{step}: {desc} FAILED -- {detail}'
           for step, desc, ok, detail in
           checklist(ir_list, r_list, target, ir_task, r_task) if not ok]
    if strict and bad:
        raise AssertionError(
            'invalid IR/R split -- refusing to train:\n  ' + '\n  '.join(bad))
    return bad


# ---------------------------------------------------------------------------
# Repair -- the "just fix it for me" path
# ---------------------------------------------------------------------------
def _demotion_order(cands, rules):
    """
    Which family member gives up its R slot first.

    Forced-IR classes go first (they are not legal in R at all), then the
    SMALLEST classes -- so whichever member survives in R is the one whose
    per-class accuracy is estimated from the most test pixels. "Hardest" is
    not observable before training; class size is, and it is the property that
    actually controls the variance of the number being reported.
    """
    return sorted(cands, key=lambda c: (c not in rules['force_ir'],
                                        rules['meta'][c]['n'], c))


def build_valid_split(seed, target=None, class_num=None, ir_task=None,
                      r_task=None, method='Rod', verbose=True):
    """
    Draw the IR/R split for `seed`, repair any rule violations, and return
    (IR_class_list, R_class_list, report_lines).

    The initial draw is byte-identical to upstream:

        random.seed(seed); random.sample(class_list, ir_task)

    on the GLOBAL random module, consuming exactly the same RNG state, so a
    seed whose natural draw already satisfies every rule produces exactly the
    split the unconstrained code would have produced. Repair uses a SEPARATE
    random.Random instance and never touches global state.

    IR order is the sample order (it defines the local 0..IR_task-1 label
    mapping in Task/sample_cached_episode); R is returned sorted, matching
    upstream's `list(set(...) - set(...))`.
    """
    t = target or CFG.TARGET
    d = CFG.DATASETS[t]
    class_num = d['classes'] if class_num is None else class_num
    ir_task = d['ir_task'] if ir_task is None else ir_task
    r_task = d['r_task'] if r_task is None else r_task

    class_list = list(range(class_num))
    if method == 'Seq':
        ir = class_list[:ir_task]
    else:
        random.seed(seed)                       # global, exactly as upstream
        ir = random.sample(class_list, ir_task)
    r = sorted(set(class_list) - set(ir))

    rules = rules_for(t)
    rep = [f'[split] target={t} seed={seed} method={method}']
    if rules is None:
        rep.append('[split] no SPLIT_RULES entry -- unconstrained upstream draw')
        validate_split(ir, r, t, ir_task, r_task)
        return ir, r, rep

    rep.append(f"[split] raw draw   IR {sorted(c + 1 for c in ir)}  "
               f"R {[c + 1 for c in r]}   (1-indexed)")

    rng = random.Random(seed ^ 0x5A1145)        # isolated; global state untouched
    rset, irset = set(r), set(ir)
    randomised = rules['demote_order'] == 'random'

    def pick(cands, k):
        """k classes to take OUT of R, from `cands`.
        'smallest' (SA): forced-IR first, then smallest -- _demotion_order.
        'random'   (KSC): forced-IR first, then a seed-isolated shuffle, so
                          no class-size preference enters the split."""
        if not randomised:
            return _demotion_order(cands, rules)[:k]
        c = sorted(cands)
        rng.shuffle(c)
        c.sort(key=lambda x: x not in rules['force_ir'])     # stable
        return c[:k]

    fam_of = {c: f for f in rules['families'] for c in f['members']}

    # ---- 1. who must leave R: ineligible classes, then family excess ------
    demote = {c for c in rset if not _r_eligible(c, rules)[0]}
    for f in rules['families']:
        inr = f['members'] & rset
        excess = len(inr - demote) - f['max_r']
        if excess > 0:
            for c in pick(inr - demote, excess):
                demote.add(c)
    rset_new = rset - demote

    # ---- 2. who must enter R: families below their min_r ------------------
    # Only reachable when some family has min_r > 0 (KSC). A deficit can only
    # be filled from that family's own IR members; families are disjoint, so
    # this cannot push any OTHER family past its max_r.
    promote = []
    for f in rules['families']:
        need = f['min_r'] - len(f['members'] & rset_new)
        if need <= 0:
            continue
        cands = sorted(c for c in f['members'] & irset if _r_eligible(c, rules)[0])
        rng.shuffle(cands)
        if len(cands) < need:
            raise RuntimeError(
                f"cannot repair the split for seed {seed}: family '{f['name']}' "
                f"needs {need} more class(es) in R but only {len(cands)} eligible "
                f"IR members exist. Infeasible rule table for SPLIT_RULES['{t}'].")
        promote += cands[:need]
        rset_new |= set(cands[:need])

    # |R| is fixed, so if the deficits pulled in more classes than the excess
    # pushed out, something else must leave R: an R class whose family is
    # above its min_r (never one that would open a new deficit).
    while len(promote) > len(demote):
        slack = [c for c in rset_new - set(promote)
                 if c not in fam_of
                 or len(fam_of[c]['members'] & rset_new) > fam_of[c]['min_r']]
        if not slack:
            raise RuntimeError(
                f"cannot repair the split for seed {seed}: family minimums need "
                f"{len(promote)} promotions but no R class can make room. "
                f"Infeasible rule table for SPLIT_RULES['{t}'].")
        c = pick([x for x in slack if x not in fam_of] or slack, 1)[0]
        demote.add(c)
        rset_new.discard(c)

    if not demote:
        rep.append('[split] raw draw already satisfies every rule -- '
                   'identical to the unconstrained split')
        validate_split(ir, r, t, ir_task, r_task)
        rep += describe_split(ir, r, t)
        return ir, r, rep

    # ---- 3. fill any remaining vacated slots ------------------------------
    # Candidates are drawn in a deterministic, seed-dependent order, but
    # non-family classes are always tried first: they can never trip a family
    # cap, so the repair is guaranteed to terminate whenever enough of them
    # exist (Salinas: 8 non-family classes, at most 4 slots ever need filling).
    # With KSC's exact counts step 2 has already filled every slot and this
    # loop exits on its first check.
    in_family = set().union(*(f['members'] for f in rules['families']))
    pool = [c for c in irset if _r_eligible(c, rules)[0] and c not in promote]
    rng.shuffle(pool)
    pool.sort(key=lambda c: c in in_family)     # stable: non-family first

    for c in pool:
        if len(promote) == len(demote):
            break
        trial = rset_new | {c}
        if all(len(f['members'] & trial) <= f['max_r'] for f in rules['families']):
            promote.append(c)
            rset_new = trial

    if len(promote) != len(demote):
        raise RuntimeError(
            f"cannot repair the split for seed {seed}: {len(demote)} classes must "
            f"leave R but only {len(promote)} eligible replacements exist. The "
            f"rule table is infeasible for r_task={r_task} -- relax min_r_samples "
            f"or raise a family's max_r in config.SPLIT_RULES['{t}'].")

    # ---- 4. apply as an in-place SWAP -----------------------------------
    # A swap, not a one-way demotion: |IR| and |R| are baked into the model
    # (D_R/D_IR head widths, the A_r/A_ir result arrays, the local label
    # mapping), so the sizes must not move. Replacing in place also keeps the
    # promoted class's position in the IR ordering, minimising the diff
    # against the unconstrained split. Pairing order is deterministic and
    # consumes no RNG.
    pair_order = sorted(demote) if randomised else _demotion_order(demote, rules)
    ir_new = list(ir)
    for gone, came in zip(pair_order, promote):
        ir_new[ir_new.index(came)] = gone
        rep.append(f'[split] swap  R->IR {name_of(gone, rules):<42} '
                   f'IR->R {name_of(came, rules)}')
    r_new = sorted(rset_new)

    validate_split(ir_new, r_new, t, ir_task, r_task)
    rep += describe_split(ir_new, r_new, t)
    if verbose:
        pass  # caller decides how to emit `rep`
    return ir_new, r_new, rep


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def describe_split(ir_list, r_list, target=None):
    """Readable per-class breakdown, one line per class, for the run log."""
    t = target or CFG.TARGET
    rules = rules_for(t)
    if rules is None:
        return [f'[split] IR {sorted(ir_list)}', f'[split] R  {sorted(r_list)}']

    fam_of = {}
    for f in rules['families']:
        for c in f['members']:
            fam_of[c] = f['name']

    out = ['[split] final partition (1-indexed ids):']
    for role, lst in (('IR', ir_list), ('R ', r_list)):
        for c in sorted(lst):
            m = rules['meta'][c]
            out.append(f'[split]   {role}  {c + 1:>2}  {m["name"]:<28} '
                       f'{m["n"]:>6} px  {fam_of.get(c, "")}')
    r_px = sum(rules['meta'][c]['n'] for c in r_list)
    floor = (f'floor {rules["min_r_samples"]}' if rules['min_r_samples'] > 0
             else 'no floor')
    out.append(f'[split] R covers {len(r_list)} classes / {r_px} px; '
               f'smallest R class {min(rules["meta"][c]["n"] for c in r_list)} px '
               f'({floor})')
    for f in rules['families']:
        inr = sorted(c + 1 for c in f['members'] & set(r_list))
        ini = sorted(c + 1 for c in f['members'] & set(ir_list))
        out.append(f"[split] family {f['name']:<9} R {inr}  IR {ini}  "
                   f"({_bound_text(f)} in R)")
    for step, desc, ok, detail in checklist(ir_list, r_list, t):
        out.append(f"[split] check {step:<7} {'PASS' if ok else 'FAIL'}  "
                   f"{desc:<30} {detail}")
    return out


# ---------------------------------------------------------------------------
# Rule 3 -- balanced few-shot draw for the IR adaptation set
# ---------------------------------------------------------------------------
def stratified_few_shot_sample(indices, k_shot, cls=None, rules=None):
    """
    Draw exactly `k_shot` labelled pixels for ONE irrelevant-task class.

    `indices` is the already-shuffled per-class index list built by
    `get_train_test_loader`; the shuffle stays where it is because the same
    list also feeds test_r/test_ir and re-ordering it here would change the
    unlabelled partitions too.

    What this adds over `indices[:k_shot]` is the guarantee, checked rather
    than assumed: a fixed count PER CLASS, never a share of the class, and a
    hard failure if a class cannot supply k_shot. Grapes_untrained (11,271 px)
    and Fallow_rough_plow (1,394 px) therefore contribute the same 5 labelled
    samples to the adaptation set, and the same 20 patches per episode after
    da_train replication.
    """
    if len(indices) < k_shot:
        who = name_of(cls, rules) if (cls is not None and rules) else f'class {cls}'
        raise ValueError(f'Rule 3: {who} has only {len(indices)} labelled pixels, '
                         f'cannot draw k_shot = {k_shot}')
    return list(indices[:k_shot])


def assert_balanced_few_shot(train_dict, ir_class_list, k_shot, r_class_list=()):
    """
    Post-condition for the whole sampling loop (Rule 3 + the zero-shot premise).

      * every IR class contributed exactly k_shot labelled pixels
      * every R class contributed ZERO -- if this fires, the IR guard in
        get_train_test_loader has regressed and the run is no longer zero-shot
    """
    for c in ir_class_list:
        got = len(train_dict.get(c, []))
        assert got == k_shot, (f'Rule 3 violated: IR class {c} contributed {got} '
                               f'labelled samples, expected exactly {k_shot}')
    for c in r_class_list:
        got = len(train_dict.get(c, []))
        assert got == 0, (f'zero-shot premise violated: R class {c} contributed '
                          f'{got} labelled samples, expected 0')


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    # Sweep every configured seed and print what the rules do to it.
    t = CFG.TARGET
    d = CFG.DATASETS[t]
    print(f'=== {t}: {d["classes"]} classes, IR {d["ir_task"]} / R {d["r_task"]} ===')
    n_repaired = 0
    for i, s in enumerate(CFG.SEEDS):
        ir, r, rep = build_valid_split(s, t)
        touched = any('swap' in line for line in rep)
        n_repaired += touched
        print(f'\n--- SEED_INDEX {i} (seed {s}){"  [REPAIRED]" if touched else ""}')
        for line in rep:
            print('   ', line)
    print(f'\n{n_repaired}/{len(CFG.SEEDS)} seeds needed repair.')
    rs = [tuple(build_valid_split(s, t)[1]) for s in CFG.SEEDS]
    print(f'{len(set(rs))}/{len(rs)} distinct R sets across the configured seeds.')
