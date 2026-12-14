"""
plot_flows.py
=============

**Copyright notice:** Copyright © 2026 Empa, Matthias Roesslein

Draw a case's recovery system as a Sankey diagram.

    ./.venv/bin/python plot_flows.py                       # the case in params_schema.py
    ./.venv/bin/python plot_flows.py data/reference/basic_test

WHAT THE MAIN FIGURE SHOWS
--------------------------
`total.png` is the whole system in one picture:

  * BARS ARE PROCESSES (Collection, Dismantling, Shredding, Steel making ...)
    and, on the right, the OUTPUTS that leave the system (Steel, Slag, Loss,
    Handed off ...).
  * After the process that takes the product apart, every COMPONENT gets a bar
    of its own (Housing, Heat exchangers ...), so what is shredded can be read
    component by component.
  * The process those components go into (shredding) is drawn ONCE PER
    COMPONENT -- Shredding: Housing, Shredding: Heat exchangers -- so the
    ferrous, copper, aluminium and loss fractions coming out of it still say
    which component they came from.
  * Every RIBBON is a flow, split into bands by COMPONENT AND ALLOY: one colour
    family per component, one shade per alloy within it. The legend gives each
    band's mass entering the system.

One figure per resource is written beside it (`figures.element_figures`), and
the Monte Carlo version is drawn by stage 04 through `figure_for_draws`.

SETTINGS (all optional, read from `figures` in `src/params_schema.py`)
-----------------------------------------------------------------------
    sankey_split             what ribbons are split by in total.png:
                             'component_material' (default), 'material',
                             'component', or 'none'
    sankey_detail            EXTRA figures, each split another way, written as
                             total_by_<level>: e.g. 'material'. Default: none
    sankey_nodes             'process' (default) or 'flow' -- the old picture,
                             one bar per flow
    sankey_components_after  the process whose outputs get component bars;
                             found from the data by default, 'none' for none
    sankey_by_component      processes drawn once per component; by default
                             the ones fed by those component bars (shredding),
                             or process numbers like '3, 4', or 'none'

Everything else -- formats, resolution, theme -- is the shared figure settings.

TWO RULES THIS FILE IS BUILT ON
-------------------------------
  * ROWS ARE NESTED. A material row is part of its component row, not an
    addition to it, so summing a flow's Value column counts the same mass
    several times. Every total is taken at ONE depth (`shallowest_of`), and
    every split sums one depth and reports what that depth does not cover as
    `(not broken down)` -- so the bands of a ribbon always add up to it.

  * A FLOW ID SAYS WHERE IT RUNS. `F3-4_ferrous` leaves process 3 for process
    4; `F4-0_slag` leaves process 4 and the system. That is all the process
    picture needs: no extra table, and a ribbon IS a flow, so its width is the
    flow's own stored mass and its Monte Carlo draws are the flow's own draws.
"""
from __future__ import annotations

import os
import re
import textwrap
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from src.figure_style import (
    PALETTE,
    USWDS_BANDS,
    canvas,
    folder_for,
    label,
    plain_label,
    write,
)
from src.params_schema import Params, current
from src.recovery_model_optimized import RecoveryModelOptimized

LAYERS = ['Layer 1', 'Layer 2', 'Layer 3', 'Layer 4']
LAYER_NAMES = ['product', 'component', 'material', 'element']

# What a ribbon can be split by, as the layers whose values make up a band.
SPLITS = {
    'none': (),
    'component': ('Layer 2',),
    'material': ('Layer 3',),
    'element': ('Layer 4',),
    'component_material': ('Layer 2', 'Layer 3'),
}
SPLIT_WORDS = {'component': 'component', 'material': 'alloy / material',
               'element': 'element', 'component_material': 'component and alloy'}
DEFAULT_SPLIT = 'component_material'

# Mass a split cannot place: parent rows with no children at the split's depth.
UNRESOLVED = '(not broken down)'
# Joins the two halves of a component-and-alloy key.
KEY_JOIN = ' · '

# F<from>-<to>[_<what>]. A 0 at either end is outside the system.
FLOW_ID = re.compile(r'^F(?P<a>\d+)-(?P<b>\d+)(?:_(?P<what>.+))?$')
LOSS_WORDS = ('loss', 'slag', 'dross', 'dust', 'waste', 'residue')
HANDOFF_WORDS = ('handoff', 'hand_off', 'handover')

# Neutral grey for bars whose ribbons are coloured by something else.
NEUTRAL = '#8a96a3'
GREY_UNRESOLVED = '#9a9a9a'
GREY_REST = '#c4c4c4'

# Text layout.
SUBTITLE_CHARS = 150     # kept for callers that read it
SUBTITLE_WRAP = 115
SUBTITLE_STEP = 17
NAME_WRAP = 28


# =============================================================================
# 1. READING THE MODEL
# =============================================================================

def depth_of(frame: pd.DataFrame) -> pd.Series:
    """How many layer columns a row populates. 1 = product, 4 = element."""
    layers = [column for column in LAYERS if column in frame.columns]
    return (frame[layers].astype(str).replace('nan', '') != '').sum(axis=1)


def describe(entry: dict) -> str:
    """A combination as a person would name it: '2050', or '2050 / HIGH'."""
    parts = [str(entry[key]) for key in
             ('Year', 'Scenario', 'Location', 'additionalSpecification')
             if entry.get(key) not in (None, '')]
    return ' / '.join(parts) if parts else 'the only combination'


def chosen_entry(folder: str, tables: dict | None = None,
                 scenario: str | None = None) -> tuple[str, int]:
    """
    Which combination the Sankeys describe, and how many there are.

    The LAST, not the first: every other output of a run is headlined on the
    last year of the selection (DEFECTS.md section 3.7). Narrow `run.years`
    to draw a different one.
    """
    model = RecoveryModelOptimized(data_folder=folder, layer_names=LAYER_NAMES,
                                   tables=tables, scenario=scenario)
    return describe(model.input_data[-1]), len(model.input_data)


def unit_drawn(params: Params) -> str:
    """
    The unit the numbers are in: `run.working_unit`, which the engine converts
    every inflow into -- NOT the inputs' declared unit, which was out by 1e6.
    """
    return params.run.working_unit


def replay(folder: str, tables: dict | None = None,
           scenario: str | None = None):
    """
    Re-run the model's process loop, recording what moves.

    Returns (edges, flows): edges maps (source flow, target flow) -> the rows
    transferred; flows maps flow id -> its rows. Replaying the model's own
    loop means the picture cannot drift from what the model does.
    """
    model = RecoveryModelOptimized(data_folder=folder, layer_names=LAYER_NAMES,
                                   tables=tables, scenario=scenario)
    entry = model.input_data[-1]
    inflows, composition, tcs = entry['inflows_df'], entry['composition_df'], entry['tcs_df']

    result = model.create_initial_flows(inflows_df=inflows, composition_df=composition)
    edges = {}
    for _, step in model.get_process_sequence_from_tcs(tcs).iterrows():
        source, target = step['Input_FlowID'], step['Output_FlowID']
        inflow = result[result['Stock/Flow ID'] == source].drop(columns=['Stock/Flow ID'])
        step_tcs = tcs[(tcs['Input_FlowID'] == source) & (tcs['Output_FlowID'] == target)]
        outflow = model.solve_process(process_tcs=step_tcs, process_inflow=inflow)
        edges[(source, target)] = outflow.copy()
        outflow['Stock/Flow ID'] = target
        result = pd.concat([result, outflow], ignore_index=True)

    result['Value'] = pd.to_numeric(result['Value'])
    flows = {flow: group for flow, group in result.groupby('Stock/Flow ID')}
    return edges, flows


# =============================================================================
# 2. THE NESTING RULE
# =============================================================================

def finest_layer(frame: pd.DataFrame) -> str:
    """
    The deepest layer this frame resolves (NOT always Layer 4: a material-keyed
    case leaves it empty). One answer for a whole frame -- use `resource_of`
    to ask row by row in a case that mixes depths.
    """
    for column in ('Layer 4', 'Layer 3', 'Layer 2'):
        if column in frame.columns and (frame[column].astype(str) != '').any():
            return column
    return 'Layer 2'


def resource_of(frame: pd.DataFrame) -> pd.Series:
    """
    What each row is a quantity OF: the value of its own deepest filled layer.
    A case can mix depths (the traction motor: magnet to elements, copper to
    materials), so this is asked row by row.
    """
    layers = [column for column in LAYERS if column in frame.columns]
    if not layers:
        return pd.Series([''] * len(frame), index=frame.index)
    deepest = frame[layers[::-1]].astype(str).replace('nan', '')
    out = deepest.iloc[:, 0].copy()
    for column in deepest.columns[1:]:
        out = out.where(out != '', deepest[column])
    return out.fillna('')


def layer_holding(frame: pd.DataFrame, element: str) -> str:
    """Which layer column actually carries `element`, for the subtitle."""
    for column in ('Layer 4', 'Layer 3', 'Layer 2'):
        if column in frame.columns and (frame[column].astype(str) == element).any():
            return column
    return 'Layer 3'


def shallowest_of(frame: pd.DataFrame, resource: str | None):
    """
    A mask for one resource's own rows, at the shallowest depth it appears at.

    A resource can match at two depths at once -- a component called `copper`
    holding a material called `copper` -- and summing both counts it twice
    (found 2026-09-28: 141.0 M kg of copper against a true 70.5 M). A deeper
    row is a sub-quantity of its parent, so only the shallowest is taken.
    `resource` None means the flow's own total: the same rule, nothing to match.
    """
    depths = depth_of(frame)
    if resource is None:
        return depths == depths.min()
    match = resource_of(frame) == resource
    if not match.any():
        return match
    return match & (depths == depths[match].min())


def mass(frame: pd.DataFrame, element: str | None) -> float:
    """Total mass in a set of rows, without double counting the nesting."""
    if frame is None or len(frame) == 0:
        return 0.0
    frame = frame.copy()
    frame['Value'] = pd.to_numeric(frame['Value'])
    return float(frame.loc[shallowest_of(frame, element), 'Value'].sum())


def split_by(frame: pd.DataFrame, layers) -> dict[str, float]:
    """
    A set of rows broken down by the values of `layers` -- one layer, or two
    for component-and-alloy keys (`Housing · S235JR`).

    Sums ONE depth: the deepest requested layer's, or the frame's shallowest if
    that is already deeper. What those rows do not cover is parent mass with no
    children there, returned as UNRESOLVED -- so the parts always add up to
    `mass(frame, None)`. Children heavier than their parent (a composition that
    does not close; 02_check_inputs reports it) are scaled down to the parent.
    """
    if isinstance(layers, str):
        layers = (layers,)
    if (frame is None or len(frame) == 0 or not layers
            or any(layer not in frame.columns for layer in layers)):
        return {}
    frame = frame.copy()
    frame['Value'] = pd.to_numeric(frame['Value'])
    total = mass(frame, None)
    if total <= 1e-12:
        return {}

    depths = depth_of(frame)
    wanted = max(max(LAYERS.index(layer) + 1 for layer in layers), int(depths.min()))
    rows = frame[depths == wanted]
    parts: dict[str, float] = {}
    if len(rows):
        names = rows[list(layers)].astype(str).replace('nan', '')
        complete = (names != '').all(axis=1)
        keys = names.agg(KEY_JOIN.join, axis=1)
        grouped = rows['Value'][complete].groupby(keys[complete]).sum()
        parts = {str(key): float(value) for key, value in grouped.items() if value > 1e-12}

    found = sum(parts.values())
    if found > total * (1 + 1e-9):
        parts = {key: value * total / found for key, value in parts.items()}
    elif total - found > 1e-9 * total:
        parts[UNRESOLVED] = total - found
    return parts


def component_rows(frame: pd.DataFrame, component: str) -> pd.DataFrame:
    """One component's rows of a flow, at every depth (its row and its alloys)."""
    if frame is None or not len(frame) or 'Layer 2' not in frame.columns:
        return frame.iloc[0:0] if frame is not None else frame
    return frame[frame['Layer 2'].astype(str) == component]


# =============================================================================
# 3. NAMES
# =============================================================================
# A name in translations.csv always wins. When `plain_label` returns no more
# than the ID with its punctuation turned into spaces, nobody wrote one, and a
# name is made: from the flow ID and the case's process table for a flow, from
# the camelCase ID for a component or alloy.

def _untranslated(key: str, shown: str) -> bool:
    """
    Whether `plain_label` only re-spaced the ID rather than translating it.

    Compared on letters and digits alone, so `Hp housing mountings and
    insulations` -- `plain_label` splitting `hpHousingMountingsAndInsulations`
    at its capitals -- counts as untranslated and gets `readable`'s cleaner
    name. Anything with a different word in it was written by someone.
    """
    flat = lambda text: re.sub(r'[^a-z0-9]', '', str(text).lower())
    return flat(shown) == flat(key)


def _label(key: str, *kinds: str) -> str:
    for kind in kinds:
        try:
            return plain_label(key, kind)
        except Exception:
            continue
    return str(key)


def readable(key: str) -> str:
    """
    `hpHousingMountingsAndInsulations` -> `Housing mountings and insulations`.

    camelCase only; a short lower-case namespace prefix (`hp`, `bev`) is
    dropped and acronyms keep their capitals. `S235JR`, `EN AW-5754`, `R32`
    are returned exactly as they are.
    """
    text = str(key)
    if not re.fullmatch(r'[a-z]+[A-Za-z0-9]*[A-Z][A-Za-z0-9]*', text):
        return text
    words = re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+', text)
    if len(words) > 1 and words[0].islower() and len(words[0]) <= 3:
        words = words[1:]
    words = [w if (w.isupper() or len(w) <= 2) else w.lower() for w in words]
    out = ' '.join(words)
    return out[:1].upper() + out[1:]


def component_name(key: str) -> str:
    """A component in plain words."""
    shown = _label(key, 'component', 'material')
    return readable(key) if _untranslated(key, shown) else shown


def material_name(key: str) -> str:
    """An alloy or material in plain words."""
    shown = _label(key, 'material')
    return readable(key) if _untranslated(key, shown) else shown


def part_name(key: str, split: str) -> str:
    """A legend entry: `Housing · S235JR`, or one name."""
    if key == UNRESOLVED:
        return key
    if KEY_JOIN in key:
        parent, child = key.split(KEY_JOIN, 1)
        return f'{component_name(parent)}{KEY_JOIN}{material_name(child)}'
    return component_name(key) if split == 'component' else material_name(key)


def process_names(folder: str | None) -> dict[str, str]:
    """
    Process number -> name, from the case's own `processes` table.

    Columns found by content, not header: the number column is the one whose
    values are all whole numbers; the name column is the first header with
    name / label / description / process in it that holds text. Anything
    unreadable gives {} and the figure says `Process 3` -- never an error.
    """
    if not folder:
        return {}
    try:
        from src import case_tables
        table = case_tables.read(folder, 'processes')
    except Exception as error:
        _say_once(folder, f'no process names: could not read the `processes` table ({error})')
        return {}
    if table is None or not len(table):
        _say_once(folder, 'no process names: the `processes` table is empty')
        return {}
    table = table.astype(str).replace('nan', '')

    flow_keyed = _names_from_flow_rows(table)
    if flow_keyed is not None:
        return flow_keyed

    # `3`, `3.0`, `P3`, `p3`, `Process 3` all mean process 3.
    clean = lambda column: (table[column].str.strip()
                            .str.replace(r'\.0$', '', regex=True)
                            .str.replace(r'^(?:process|proc|p)[\s_\-]*', '', regex=True,
                                         flags=re.IGNORECASE))
    number_col = next((c for c in table.columns
                       if (clean(c) != '').any()
                       and clean(c)[clean(c) != ''].str.fullmatch(r'\d+').all()), None)
    if number_col is None:
        _say_once(folder, f'no process names: no column of process numbers in the '
                          f'`processes` table (columns: {", ".join(map(str, table.columns))})')
        return {}
    ranked = [c for c in table.columns if c != number_col and any(
        word in str(c).lower() for word in ('name', 'label', 'description', 'process'))]
    ranked += [c for c in table.columns if c != number_col and c not in ranked]
    for column in ranked:
        names = table[column].str.strip()
        if (names != '').any() and not names.str.fullmatch(r'[\d.]*').all():
            return {n: name for n, name in zip(clean(number_col), names) if n and name}
    _say_once(folder, f'no process names: no column of names in the `processes` table '
                      f'(columns: {", ".join(map(str, table.columns))})')
    return {}


def _humanise(name: str) -> str:
    """`shredding_and_sorting` -> `Shredding and sorting`, unless translated."""
    shown = _label(name, 'process')
    if not _untranslated(name, shown):
        return shown
    text = re.sub(r'[_\s]+', ' ', str(name)).strip()
    return text[:1].upper() + text[1:]


def _names_from_flow_rows(table: pd.DataFrame) -> dict[str, str] | None:
    """
    A `processes` table keyed BY FLOW, one row per transfer:

        Input_FlowID  Output_FlowID   process                technology
        F2-3          F3-4_ferrous    shredding_and_sorting  shredder_magnetic
        F3-4_ferrous  F4-0_steel      steelmaking            EAF

    The process a row describes is the one between its two flows: the number
    the output flow leaves from (F3-4_ferrous leaves 3), or failing that the
    one the input flow goes to. Where every row of a process names the same
    technology it is added -- `Steelmaking (EAF)`; shredding, with three
    separators, stays `Shredding and sorting`.

    None when the table does not look like this, so the number-keyed reading
    below gets its turn.
    """
    columns = {str(c).strip().lower(): c for c in table.columns}
    output_col = columns.get('output_flowid') or columns.get('output_flow_id')
    input_col = columns.get('input_flowid') or columns.get('input_flow_id')
    name_col = next((columns[k] for k in ('process', 'process_name', 'name', 'label')
                     if k in columns), None)
    if name_col is None or (output_col is None and input_col is None):
        return None
    tech_col = columns.get('technology')

    names: dict[str, str] = {}
    techs: dict[str, set[str]] = {}
    for _, row in table.iterrows():
        number = None
        if output_col is not None:
            match = FLOW_ID.match(str(row[output_col]).strip())
            if match and match['a'] != '0':
                number = match['a']
        if number is None and input_col is not None:
            match = FLOW_ID.match(str(row[input_col]).strip())
            if match and match['b'] != '0':
                number = match['b']
        name = str(row[name_col]).strip()
        if number is None or not name:
            continue
        names.setdefault(number, name)
        if tech_col is not None:
            techs.setdefault(number, set()).add(str(row[tech_col]).strip())
    if not names:
        return None
    out = {}
    for number, name in names.items():
        label_ = _humanise(name)
        used = {t for t in techs.get(number, set()) if t}
        if len(used) == 1 and len(techs.get(number, set())) == 1:
            tech = _humanise(next(iter(used)))
            # Not when it only repeats the name: `Aluminium remelting · Remelting`.
            if tech.lower() not in label_.lower():
                label_ = f'{label_}{TECH_JOIN}{tech}'
        out[number] = label_
    return out


_SAID: set[str] = set()


def _say_once(folder: str, message: str) -> None:
    """Print a diagnostic once per case, not once per figure."""
    if (folder, message) not in _SAID:
        _SAID.add((folder, message))
        print(f'  {os.path.basename(str(folder).rstrip("/"))}: {message} -- bars say '
              f'`Process <n>`.')


# Between a process's name and its technology on a bar: `Steelmaking · EAF`.
TECH_JOIN = ' \u00b7 '


def _process_label(number: str, processes: dict[str, str], short: bool = True) -> str:
    """
    A process's name. `short` (the default, for use inside other names such as
    `Slag from Steelmaking`) drops the technology; the bar itself shows it.
    """
    name = processes.get(number) or f'Process {number}'
    if short:
        name = name.split(TECH_JOIN)[0]
    return name[:1].upper() + name[1:]


def flow_name(node: str, processes: dict[str, str] | None = None) -> str:
    """
    A flow as a person would name it.

        F1-2            Collection → Dismantling
        F2-0_handoff    Handed off at Dismantling
        F3-4_ferrous    Ferrous → Steel making
        F3-0_loss       Loss at Shredding
        F4-0_slag       Slag from Steel making
    """
    shown = plain_label(node, 'flow')
    if not _untranslated(node, shown):
        return shown
    match = FLOW_ID.match(str(node))
    if not match:
        return shown
    processes = processes or {}
    a, b, what = match['a'], match['b'], match['what']
    process = lambda n: _process_label(n, processes)
    thing = (what or '').replace('_', ' ').strip()
    thing = thing[:1].upper() + thing[1:]
    low = (what or '').lower()
    if b == '0':
        if any(word in low for word in HANDOFF_WORDS):
            name = f'Handed off at {process(a)}'
        elif not what:
            name = f'Leaving {process(a)}'
        elif low == 'loss':
            name = f'Loss at {process(a)}'
        else:
            name = f'{thing} from {process(a)}'
    elif a == '0':
        name = f'{thing or "Input"} → {process(b)}'
    elif what:
        name = f'{thing} → {process(b)}'
    else:
        name = f'{process(a)} → {process(b)}'
    return name[:1].upper() + name[1:]


def flow_names(nodes, folder: str | None) -> dict[str, str]:
    """`flow_name` for every node, reading the process table once."""
    processes = process_names(folder)
    return {node: flow_name(node, processes) for node in nodes}


# =============================================================================
# 4. COLOURS
# =============================================================================

def _hex(rgb) -> str:
    return '#%02x%02x%02x' % tuple(int(round(255 * c)) for c in rgb[:3])


def _colour_pool() -> list[str]:
    """
    The project palette (CVD-safe), then matplotlib's tab20 -- never a colour
    the bars use (process blue, recovered green, loss red, handoff grey), so a
    band can't be mistaken for a process or an output.
    """
    from matplotlib import colormaps
    tab = colormaps['tab20']
    extra = [_hex(tab(i)) for i in range(0, 20, 2)] + [_hex(tab(i)) for i in range(1, 20, 2)]
    taken = {str(c).lower() for c in USWDS_BANDS.values()}
    return [c for c in dict.fromkeys(list(PALETTE) + extra) if c.lower() not in taken]


def _shade(colour: str, step: int, of: int) -> str:
    """
    The `step`-th of `of` shades of one colour, spread dark to light with a
    small hue step, alternating ends so the largest neighbours differ most.
    """
    import colorsys
    from matplotlib.colors import to_rgb
    if of <= 1:
        return colour
    hue, _, sat = colorsys.rgb_to_hls(*to_rgb(colour))
    levels = np.linspace(0.30, 0.80, of)
    order = list(dict.fromkeys(i for pair in zip(range(of), range(of - 1, -1, -1))
                               for i in pair))[:of]
    level = float(levels[order[step]])
    hue = (hue + 0.035 * (order[step] - (of - 1) / 2) / max(of - 1, 1)) % 1.0
    sat = min(1.0, sat * (1.05 if level < 0.55 else 0.85))
    return _hex(colorsys.hls_to_rgb(hue, level, sat))


def _is_rest(name: str) -> bool:
    return str(name).strip().lower() == 'rest'


def part_colours(keys: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """
    One colour per band key, in the order given (largest first), and one base
    colour per component.

    Component-and-alloy keys take their COMPONENT's colour, shaded per alloy.
    The unresolved remainder is grey; `rest` is grey, or its component's
    colour greyed so it still says where it came from.
    """
    from matplotlib.colors import to_rgb
    pool = iter(_colour_pool() * 4)
    members: dict[str, list[str]] = {}
    for key in keys:
        if KEY_JOIN in key:
            members.setdefault(key.split(KEY_JOIN)[0], []).append(key)

    colours: dict[str, str] = {}
    families: dict[str, str] = {}
    for key in keys:
        if key == UNRESOLVED:
            colours[key] = GREY_UNRESOLVED
        elif KEY_JOIN in key:
            parent, child = key.split(KEY_JOIN, 1)
            if parent not in families:
                families[parent] = GREY_REST if _is_rest(parent) else next(pool)
            if _is_rest(child):
                base = np.array(to_rgb(families[parent]))
                colours[key] = _hex(0.35 * base + 0.65 * 0.77)
            else:
                colours[key] = _shade(families[parent], members[parent].index(key),
                                      len(members[parent]))
        elif _is_rest(key):
            colours[key] = GREY_REST
        else:
            colours[key] = next(pool)
            families[key] = colours[key]
    return colours, families


def _role_colour(node: str, roles: dict[str, str] | None, sources: set[str]) -> str:
    """Role-based USWDS Grade 60 colour, so even 30-bar Sankeys stay CVD-safe."""
    if roles and node in roles:
        return USWDS_BANDS.get(roles[node], USWDS_BANDS['intermediate'])
    low = node.lower()
    if any(word in low for word in ('loss', 'slag', 'dross')):
        return USWDS_BANDS['loss']
    if node not in sources:
        return USWDS_BANDS['recovered']
    return USWDS_BANDS['intermediate']


# Kept under its old name for anything that imports it.
_sankey_node_colour = _role_colour


# =============================================================================
# 5. THE PICTURE AS DATA
# =============================================================================

@dataclass
class Sankey:
    """Everything `render` needs, built by `process_sankey` or `flow_sankey`."""
    nodes: dict[str, float]                       # bar -> mass
    links: list[tuple[str, str, float]]           # (from bar, to bar, mass)
    names: dict[str, str] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    node_colours: dict[str, str] = field(default_factory=dict)
    segments: dict[tuple[str, str], dict[str, float]] | None = None
    node_draws: dict[str, np.ndarray] = field(default_factory=dict)
    link_draws: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    counted: str = ''
    band_order: list[str] = field(default_factory=list)       # legend order
    band_colours: dict[str, str] = field(default_factory=dict)


@dataclass
class Piece:
    """One ribbon's worth of a flow: the whole flow, or one component of it."""
    component: str | None
    value: float
    parts: dict[str, float] | None = None
    draws: np.ndarray | None = None


def node_mode(params: Params | None = None) -> str:
    """`figures.sankey_nodes`: 'process' (default) or 'flow'."""
    value = _setting(params, 'sankey_nodes', 'process')
    return value if value in ('process', 'flow') else 'process'


def split_mode(params: Params | None = None) -> str:
    """`figures.sankey_split`: what total.png's ribbons are split by."""
    value = _setting(params, 'sankey_split', DEFAULT_SPLIT)
    return value if value in SPLITS else DEFAULT_SPLIT


def detail_levels(params: Params | None = None) -> tuple[str, ...]:
    """`figures.sankey_detail`: extra total_by_<level> figures. Default none."""
    if params is None:
        try:
            params = current()
        except Exception:
            return ()
    setting = getattr(getattr(params, 'figures', None), 'sankey_detail', None)
    if setting is None:
        return ()
    if isinstance(setting, str):
        setting = setting.replace(';', ',').split(',')
    levels = tuple(str(level).strip().lower() for level in setting if str(level).strip())
    unknown = [level for level in levels if level not in SPLITS or level == 'none']
    if unknown:
        print(f'  figures.sankey_detail: ignoring {", ".join(unknown)} '
              f'(choose from {", ".join(k for k in SPLITS if k != "none")})')
    return tuple(level for level in levels if level in SPLITS and level != 'none')


def _setting(params, name: str, default: str) -> str:
    if params is None:
        try:
            params = current()
        except Exception:
            return default
    value = getattr(getattr(params, 'figures', None), name, None)
    return str(value).strip().lower() if value not in (None, '') else default


def component_stage(flow_depths: dict[str, int], setting=None) -> str | None:
    """
    WHICH PROCESS TAKES THE PRODUCT APART: the first where what arrives is
    whole products (depth 1) and what leaves is components (depth 2+).
    Process 2, dismantling, in the heat pump case. `setting` overrides it with
    a process number, or 'none' for no component bars.
    """
    if setting not in (None, ''):
        text = str(setting).strip().lower()
        if text in ('none', 'no', 'false', 'off', '0'):
            return None
        return text.lstrip('p')
    into, out_of = {}, {}
    for flow, depth in flow_depths.items():
        match = FLOW_ID.match(str(flow))
        if match:
            out_of.setdefault(match['a'], []).append(depth)
            into.setdefault(match['b'], []).append(depth)
    for number in sorted(set(into) & set(out_of) - {'0'}, key=int):
        if max(into[number]) <= 1 and min(out_of[number]) >= 2:
            return number
    return None


def processes_by_component(flow_ids, stage: str | None, setting=None) -> set[str]:
    """
    WHICH PROCESSES ARE DRAWN ONCE PER COMPONENT, so their outputs keep saying
    which component they came from.

    By default the processes fed straight from the dismantling stage --
    shredding, in the heat pump case. `figures.sankey_by_component` overrides
    it: process numbers (`'3'`, `'3, 4'`), or `'none'`.
    """
    if setting not in (None, ''):
        if isinstance(setting, (list, tuple, set)):
            items = [str(x) for x in setting]
        else:
            items = str(setting).replace(';', ',').split(',')
        items = [x.strip().lower().lstrip('p') for x in items if x.strip()]
        if not items or items[0] in ('none', 'no', 'false', 'off'):
            return set()
        return {x for x in items if x.isdigit() and x != '0'}
    if stage is None:
        return set()
    out = set()
    for flow in flow_ids:
        match = FLOW_ID.match(str(flow))
        if match and match['a'] == stage and match['b'] != '0':
            out.add(match['b'])
    return out


def _by_component_setting(params=None):
    if params is None:
        try:
            params = current()
        except Exception:
            return None
    return getattr(getattr(params, 'figures', None), 'sankey_by_component', None)


def _components_setting(params=None):
    if params is None:
        try:
            params = current()
        except Exception:
            return None
    return getattr(getattr(params, 'figures', None), 'sankey_components_after', None)


def _bar(number: str) -> str:
    return f'P{number}'


def _is_process(bar: str) -> bool:
    return bar.startswith('P') and bar[1:].isdigit()


def _is_component(bar: str) -> bool:
    """A bar that belongs to one component: C<n>:<c> or S<n>:<c>."""
    return bar[:1] in ('C', 'S') and ':' in bar


def assemble(pieces: dict[str, list[Piece]], processes: dict[str, str],
             roles: dict[str, str] | None = None, split: bool = False,
             stage: str | None = None,
             by_component: frozenset[str] | set[str] = frozenset()) -> Sankey | None:
    """
    Flows (as pieces) -> process bars, component bars and output bars.

    Two kinds of component bar:
      C<stage>:<component>   after the process that takes the product apart
                             (`stage`): Dismantling → Housing → ...
      S<n>:<component>       a process in `by_component` drawn ONCE PER
                             COMPONENT instead of as one bar -- Shredding:
                             Housing, Shredding: Heat exchangers -- so what
                             leaves it still says which component it came from.

    A flow F<a>-<b> becomes a ribbon from process a to process b. One cut into
    components goes through a bar per component on the way. A flow to 0 ends
    on an output bar named after it; one from 0 starts on an input bar.
    None if any flow ID does not read as F<a>-<b>.
    """
    parsed = {flow: FLOW_ID.match(str(flow)) for flow in pieces}
    if not parsed or any(match is None for match in parsed.values()):
        return None
    roles = roles or {}

    links: dict[tuple[str, str], float] = {}
    segments: dict[tuple[str, str], dict[str, float]] = {}
    link_draws: dict[tuple[str, str], np.ndarray] = {}
    names: dict[str, str] = {}
    bar_roles: dict[str, str] = {}

    def add(pair, piece: Piece):
        links[pair] = links.get(pair, 0.0) + piece.value
        if split:
            merged = segments.setdefault(pair, {})
            for key, share in (piece.parts or {}).items():
                merged[key] = merged.get(key, 0.0) + share
        if piece.draws is not None:
            link_draws[pair] = link_draws.get(pair, 0) + piece.draws

    for flow, flow_pieces in pieces.items():
        a, b = parsed[flow]['a'], parsed[flow]['b']
        if a == '0':
            source = flow
            names[source] = flow_name(flow, processes)
        else:
            source = _bar(a)
            names[source] = _process_label(a, processes, short=False)
        if b == '0':
            target = flow
            names[target] = flow_name(flow, processes)
            if flow in roles:
                bar_roles[target] = roles[flow]
        else:
            target = _bar(b)
            names[target] = _process_label(b, processes, short=False)

        for piece in flow_pieces:
            if piece.value <= 1e-12:
                continue
            component = piece.component
            if component is None:
                add((source, target), piece)
                continue
            start, end = source, target
            if a in by_component:
                start = f'S{a}:{component}'
                names[start] = f'{_process_label(a, processes)}: {component_name(component)}'
            if b in by_component:
                end = f'S{b}:{component}'
                names[end] = f'{_process_label(b, processes)}: {component_name(component)}'
            if a == stage and a not in by_component:
                middle = f'C{a}:{component}'
                names[middle] = component_name(component)
                add((start, middle), piece)
                add((middle, end), piece)
            else:
                add((start, end), piece)

    if not links:
        return None
    used = {bar for pair in links for bar in pair}
    names = {bar: name for bar, name in names.items() if bar in used}
    # A PROCESS NOBODY NAMED THAT NOTHING ENTERS is where the inflow starts
    # (process 1: the processes table only lists transfers, and nothing is
    # transferred into it). It is called after the flow leaving it if
    # translations.csv names that flow, else `Inflow`.
    targets = {t for t, in ((t,) for _, t in links)}
    for bar in list(names):
        if _is_process(bar) and bar[1:] not in processes and bar not in targets:
            leaving_ = [f for f in pieces if FLOW_ID.match(str(f))
                        and FLOW_ID.match(str(f))['a'] == bar[1:]]
            shown = [plain_label(f, 'flow') for f in leaving_]
            given = [x for f, x in zip(leaving_, shown) if not _untranslated(f, x)]
            names[bar] = given[0] if len(given) == 1 else 'Inflow'
    # TWO BARS, ONE NAME -- `Slag` from steel making and `Slag` from copper
    # smelting, when translations.csv names both flows just `Slag`. Each gets
    # the process it leaves, so they can be told apart.
    seen: dict[str, list[str]] = {}
    for bar, name in names.items():
        seen.setdefault(name.strip().lower(), []).append(bar)
    for bars in seen.values():
        if len(bars) < 2:
            continue
        for bar in bars:
            match = FLOW_ID.match(bar)
            if match and match['a'] != '0':
                names[bar] = f'{names[bar]} ({_process_label(match["a"], processes)})'
    into, out_of = {}, {}
    draws_in, draws_out = {}, {}
    for (source, target), value in links.items():
        out_of[source] = out_of.get(source, 0.0) + value
        into[target] = into.get(target, 0.0) + value
        if (source, target) in link_draws:
            draws_out[source] = draws_out.get(source, 0) + link_draws[(source, target)]
            draws_in[target] = draws_in.get(target, 0) + link_draws[(source, target)]
    # A bar's mass is what passes through it -- the larger side, so a bar is
    # never thinner than a ribbon touching it.
    bars = set(into) | set(out_of)
    nodes = {bar: max(into.get(bar, 0.0), out_of.get(bar, 0.0)) for bar in bars}
    node_draws = {}
    for bar in bars:
        side = draws_out if out_of.get(bar, 0.0) >= into.get(bar, 0.0) else draws_in
        if bar in side:
            node_draws[bar] = side[bar]

    def order(bar):
        if _is_process(bar):
            return (0, int(bar[1:]), '')
        if _is_component(bar):
            return (1, int(re.match(r'[CS](\d+)', bar).group(1)), bar)
        return (2, 0, bar)
    nodes = {bar: nodes[bar] for bar in sorted(nodes, key=order)}
    for bar in nodes:
        if _is_process(bar) or _is_component(bar):
            bar_roles[bar] = 'intermediate'

    n_bars = len(nodes)
    n_parts = sum(1 for bar in nodes if _is_component(bar))
    counted = (f'{n_bars - n_parts} processes and outputs'
               + (f', {n_parts} per-component bar{"s" if n_parts != 1 else ""}' if n_parts else '')
               + f', {len(links)} ribbons')
    return Sankey(nodes=nodes, links=[(s, t, v) for (s, t), v in links.items()],
                  names=names, roles=bar_roles,
                  segments=segments if split else None,
                  node_draws=node_draws, link_draws=link_draws, counted=counted)


def _deterministic_pieces(flows: dict[str, pd.DataFrame], resource: str | None,
                          layers: tuple[str, ...], cut: set[str]) -> dict[str, list[Piece]]:
    """
    Each flow as pieces: whole, or one per component if it leaves a process in
    `cut` (the dismantling stage, and every process drawn per component).
    """
    pieces = {}
    for flow, frame in flows.items():
        total = mass(frame, resource)
        if total <= 1e-12:
            continue
        match = FLOW_ID.match(str(flow))
        components = []
        if match and match['a'] in cut and 'Layer 2' in frame.columns:
            components = [c for c in frame['Layer 2'].astype(str).unique() if c not in ('', 'nan')]
        if not components:
            pieces[flow] = [Piece(None, total, split_by(frame, layers) if layers else None)]
            continue
        flow_pieces = []
        for component in components:
            rows = component_rows(frame, component)
            value = mass(rows, resource)
            if value > 1e-12:
                flow_pieces.append(Piece(component, value,
                                         split_by(rows, layers) if layers else None))
        missing = total - sum(piece.value for piece in flow_pieces)
        if missing > 1e-9 * total:
            flow_pieces.append(Piece(UNRESOLVED, missing,
                                     {UNRESOLVED: missing} if layers else None))
        pieces[flow] = flow_pieces
    return pieces


def process_sankey(flows: dict[str, pd.DataFrame], resource: str | None = None,
                   split: str = DEFAULT_SPLIT, processes: dict[str, str] | None = None,
                   roles: dict[str, str] | None = None, params=None) -> Sankey | None:
    """The deterministic picture with processes as bars. None if not possible."""
    layers = SPLITS.get(split, ()) if resource is None else ()
    depths = {flow: int(depth_of(frame).min()) for flow, frame in flows.items()
              if frame is not None and len(frame)}
    stage = component_stage(depths, _components_setting(params))
    split_up = processes_by_component(flows, stage, _by_component_setting(params))
    cut = ({stage} if stage else set()) | split_up
    pieces = _deterministic_pieces(flows, resource, layers, cut)
    sankey = assemble(pieces, processes or {}, roles, split=bool(layers),
                      stage=stage, by_component=split_up)
    if sankey is None:
        return None
    _colour(sankey, split if layers else 'none')
    return sankey


def flow_sankey(edges, flows, resource: str | None = None, split: str = 'none',
                names: dict[str, str] | None = None,
                roles: dict[str, str] | None = None) -> Sankey | None:
    """The old picture: one bar per flow, ribbons are transfers between flows."""
    layers = SPLITS.get(split, ()) if resource is None else ()
    nodes = {flow: mass(frame, resource) for flow, frame in flows.items()}
    nodes = {flow: value for flow, value in nodes.items() if value > 1e-12}
    links, segments = [], {}
    for (source, target), frame in edges.items():
        if source not in nodes or target not in nodes:
            continue
        value = mass(frame, resource)
        if value <= 1e-12:
            continue
        links.append((source, target, value))
        if layers:
            segments[(source, target)] = split_by(frame, layers)
    if not links:
        return None
    sankey = Sankey(nodes=nodes, links=links, names=dict(names or {}),
                    roles=dict(roles or {}), segments=segments if layers else None,
                    counted=f'{len(nodes)} flows, {len(links)} transfers')
    _colour(sankey, split if layers else 'none')
    return sankey


def _colour(sankey: Sankey, split: str) -> None:
    """
    Fix every band's colour and every component bar's colour.

    Split by component (alone or with alloy): a component bar is its
    component's colour. Split by alloy alone: component bars are neutral, so
    a bar is never read as an alloy. Not split: component bars take colours of
    their own, and so do the ribbons into and out of them.
    """
    totals: dict[str, float] = {}
    for parts in (sankey.segments or {}).values():
        for key, share in parts.items():
            totals[key] = totals.get(key, 0.0) + share
    bars = [bar for bar in sankey.nodes if _is_component(bar)]

    if sankey.segments is not None and totals:
        # NEGLIGIBLE BANDS ARE DROPPED: anything under a millionth of the
        # whole would be an invisible sliver and a legend line reading 0.0.
        # Their mass stays in the ribbon; it just is not drawn as a band.
        whole = sum(totals.values()) or 1.0
        tiny = {k for k, v in totals.items() if v < 1e-6 * whole}
        for parts in sankey.segments.values():
            for key in tiny & set(parts):
                parts.pop(key)
        totals = {k: v for k, v in totals.items() if k not in tiny}
        keys = sorted((k for k in totals if k != UNRESOLVED), key=lambda k: -totals[k])
        if split == 'component_material':
            family = {}
            for key in keys:
                parent = key.split(KEY_JOIN)[0]
                family[parent] = family.get(parent, 0.0) + totals[key]
            keys.sort(key=lambda k: (_is_rest(k.split(KEY_JOIN)[0]),
                                     -family[k.split(KEY_JOIN)[0]],
                                     k.split(KEY_JOIN)[0], -totals[k]))
        if UNRESOLVED in totals:
            keys.append(UNRESOLVED)
        colours, families = part_colours(keys)
        sankey.band_order, sankey.band_colours = keys, colours
        for bar in bars:
            component = bar.split(':', 1)[1]
            sankey.node_colours[bar] = (families.get(component, NEUTRAL)
                                        if split in ('component', 'component_material')
                                        else NEUTRAL)
        return

    sankey.band_order, sankey.band_colours = [], {}
    if bars:
        size = {}
        for bar in bars:
            component = bar.split(':', 1)[1]
            size[component] = size.get(component, 0.0) + sankey.nodes[bar]
        keys = sorted((c for c in size if c != UNRESOLVED), key=lambda c: -size[c])
        if UNRESOLVED in size:
            keys.append(UNRESOLVED)
        colours, _ = part_colours(keys)
        for bar in bars:
            sankey.node_colours[bar] = colours[bar.split(':', 1)[1]]


def legend_of(sankey: Sankey, split: str, unit: str) -> list[tuple[str | None, str | None]]:
    """
    (name, colour) per band, largest first, each with its mass entering the
    system (the split of everything leaving the first column). A (None, None)
    entry starts a new legend row: each component gets its own.
    """
    keys = sankey.band_order
    if not keys:
        return []
    inbound = {t for _, t, _ in sankey.links}
    entering: dict[str, float] = {}
    for source, target, _ in sankey.links:
        if source in inbound:
            continue
        for key, share in (sankey.segments.get((source, target)) or {}).items():
            entering[key] = entering.get(key, 0.0) + share
    legend, previous = [], None
    for key in keys:
        if (split == 'component_material' and previous is not None
                and key.split(KEY_JOIN)[0] != previous.split(KEY_JOIN)[0]):
            legend.append((None, None))
        text = part_name(key, split)
        if entering.get(key):
            text = f'{text}  {entering[key]:,.1f}'
        legend.append((text, sankey.band_colours[key]))
        previous = key
    return legend


def assign_columns(nodes: list[str], links: list[tuple]) -> dict[str, int]:
    """Place each bar in a column: one further right than its furthest source."""
    column = {node: 0 for node in nodes}
    for _ in range(len(nodes)):
        changed = False
        for source, target, _ in links:
            if column[target] < column[source] + 1:
                column[target] = column[source] + 1
                changed = True
        if not changed:
            break
    return column


# =============================================================================
# 6. DRAWING
# =============================================================================

def _ribbon_path(x0, x1, top0, top1, bottom0, bottom1) -> Path:
    """A filled ribbon between two S-curves, from (x0, top0..bottom0) to x1."""
    mid = (x0 + x1) / 2
    return Path([(x0, top0), (mid, top0), (mid, top1), (x1, top1),
                 (x1, bottom1), (mid, bottom1), (mid, bottom0), (x0, bottom0), (x0, top0)],
                [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                 Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY])


def render(nodes, links, column, title, subtitle, theme: str,
           intervals=None, roles: dict[str, str] | None = None,
           link_intervals: dict[tuple[str, str], tuple[float, float]] | None = None,
           segments: dict[tuple[str, str], dict[str, float]] | None = None,
           segment_colours: dict[str, str] | None = None,
           legend: list[tuple[str | None, str | None]] | None = None,
           names: dict[str, str] | None = None,
           node_colours: dict[str, str] | None = None):
    """
    Lay out and draw a Sankey. Bar height and ribbon width are mass.

      segments        ribbon -> {band: mass}: the ribbon is drawn as stacked,
                      filled bands in `segment_colours` order. Its total width,
                      and so the layout, is unchanged by the split.
      link_intervals  ribbon -> (P2.5, P97.5): a Monte Carlo halo -- solid core
                      at the lower bound, translucent envelope to the upper.
      intervals       bar -> (P2.5, P97.5), printed beside the bar.
      legend          (name, colour) pairs under the diagram; (None, None)
                      starts a new row.
      names           bar -> label (long ones wrap); default `plain_label`.
      node_colours    bar -> colour, overriding its role colour; ribbons into
                      such a bar take its colour when not split.
    """
    names = names or {}
    width = 1280 if intervals else 1100
    height = 760 if intervals else 600
    base_right = 280 if intervals else 190
    left, right, top, bottom = 24, base_right, 86, 36
    if names:
        longest = max((min(len(name), NAME_WRAP) for name in names.values()), default=0)
        right = max(right, int(longest * 5.6) + 44)
        width += right - base_right
    node_width = 16
    gap = 46 if intervals else 30

    lines = textwrap.wrap(subtitle, SUBTITLE_WRAP) or ['']
    top += SUBTITLE_STEP * (len(lines) - 1)

    # The legend is added BELOW the plot, so it never squeezes the ribbons.
    longest_entry = max((len(n) for n, _ in (legend or []) if n), default=0)
    cell, row_height = max(215, int(longest_entry * 5.4) + 34), 19
    per_row = max(1, int((width - 2 * left) // cell))
    placed_legend, row, col = [], 0, 0
    for name, swatch in (legend or []):
        if name is None:
            if col:
                row, col = row + 1, 0
            continue
        if col == per_row:
            row, col = row + 1, 0
        placed_legend.append((row, col, name, swatch))
        col += 1
    plot_height = height
    if placed_legend:
        height += 28 + (placed_legend[-1][0] + 1) * row_height

    # Columns: outputs (bars nothing leaves) all go to the far right.
    sources = {s for s, _, _ in links}
    max_col = max(column.values(), default=0)
    columns: dict[int, list[str]] = {}
    for node in nodes:
        index = max_col if (max_col > 0 and node not in sources) else column[node]
        columns.setdefault(index, []).append(node)

    # Order within a column: biggest first in the first, then by the average
    # position of what feeds each bar, so ribbons cross as little as possible.
    order: dict[str, int] = {}
    for index in sorted(columns):
        if index == 0:
            columns[index].sort(key=lambda n: -nodes[n])
        else:
            def barycentre(node: str) -> float:
                feeding = [order[s] for s, t, _ in links if t == node and s in order]
                return sum(feeding) / len(feeding) if feeding else 0.0
            columns[index].sort(key=lambda n: (barycentre(n), -nodes[n]))
        for position, node in enumerate(columns[index]):
            order[node] = position

    usable = plot_height - top - bottom
    tallest = max(sum(nodes[n] for n in group) for group in columns.values())
    busiest = max(len(group) for group in columns.values())
    scale = (usable - gap * (busiest - 1)) / tallest if tallest else 1.0
    span = (width - left - right - node_width) / max(1, max(columns) or 1)

    box, cursor = {}, {}
    for index, group in columns.items():
        y = top
        for node in group:
            size = max(nodes[node] * scale, 1.5)
            box[node] = (left + index * span, y, size)
            cursor[node] = {'out': y, 'in': y}
            y += size + gap

    figure, axes, colours = canvas(width, height, theme)
    label(axes, left, 24, title, 14.5, colours['title'], 'normal')
    axes.text(left, 48, '\n'.join(lines), fontsize=10, color=colours['sub'],
              fontweight='normal', ha='left', va='top', linespacing=1.3,
              parse_math=False)

    colour = {node: _role_colour(node, roles, sources) for node in nodes}
    colour.update(node_colours or {})
    ribbon_colour = lambda s, t: (node_colours or {}).get(t) or colour[s]

    # Ribbons first, so bars and labels sit on top. Biggest first, so a bar's
    # largest ribbon leaves from its top.
    for source, target, value in sorted(links, key=lambda link: -link[2]):
        if value <= 0:
            continue
        thickness = max(value * scale, 0.8)
        x0 = box[source][0] + node_width
        x1 = box[target][0]
        top0, top1 = cursor[source]['out'], cursor[target]['in']
        cursor[source]['out'] += thickness
        cursor[target]['in'] += thickness

        parts = (segments or {}).get((source, target))
        band = (link_intervals or {}).get((source, target))
        if parts:
            whole = sum(parts.values()) or 1.0
            a0, a1 = top0, top1
            for key in (segment_colours or {}):
                share = parts.get(key, 0.0)
                if share <= 0:
                    continue
                part = thickness * share / whole
                axes.add_patch(PathPatch(_ribbon_path(x0, x1, a0, a1, a0 + part, a1 + part),
                                         facecolor=segment_colours[key],
                                         edgecolor=colours['bg'], linewidth=0.35,
                                         alpha=0.78))
                a0, a1 = a0 + part, a1 + part
            continue

        y0, y1 = top0 + thickness / 2, top1 + thickness / 2
        mid = (x0 + x1) / 2
        centre = Path([(x0, y0), (mid, y0), (mid, y1), (x1, y1)],
                      [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
        shade = ribbon_colour(source, target)
        if band is not None and (band[1] - band[0]) > 1e-6 * max(value, 1e-12):
            axes.add_patch(PathPatch(centre, fill=False, edgecolor=shade, alpha=0.18,
                                     linewidth=max(band[1] * scale, thickness),
                                     capstyle='butt', joinstyle='round'))
            axes.add_patch(PathPatch(centre, fill=False, edgecolor=shade, alpha=0.52,
                                     linewidth=max(band[0] * scale, 0.6),
                                     capstyle='butt', joinstyle='round'))
        else:
            axes.add_patch(_patch_filled(x0, x1, top0, top1, thickness, shade))

    # Bars, each with one text block: name, mass, optional interval.
    text_size = 9.5
    placed: list[tuple[float, float]] = []
    for node, (x, y, size) in box.items():
        axes.add_patch(Rectangle((x, y), node_width, size, facecolor=colour[node],
                                 edgecolor='none'))
        name = names.get(node) or plain_label(node, 'flow')
        name = '\n'.join(textwrap.wrap(name, NAME_WRAP)) or name
        if intervals and node in intervals:
            low, high = intervals[node]
            text = f'{name}\n{nodes[node]:,.1f}  [{low:,.1f} – {high:,.1f}]'
        else:
            text = f'{name}\n{nodes[node]:,.1f}'
        text_x = x + node_width + 8
        # Optical centring for Luciole: descenders pad va='center' unevenly.
        lift = (0.107 if any(ch in name for ch in 'gjpqy') else 0.050) * text_size
        text_y = y + size / 2.0 + lift
        block = 15 * (text.count('\n') + 1)
        while any(abs(text_x - px) < 120 and abs(text_y - py) < block for px, py in placed):
            text_y += block
        placed.append((text_x, text_y))
        axes.text(text_x, text_y, text, fontsize=text_size, color=colours['node'],
                  fontweight='normal', ha='left', va='center', linespacing=1.25,
                  parse_math=False,
                  bbox=dict(facecolor=colours['bg'], edgecolor='none', alpha=0.85, pad=1.5))

    for row, col, name, swatch in placed_legend:
        x, y = left + col * cell, plot_height + 4 + row * row_height
        axes.add_patch(Rectangle((x, y), 12, 10, facecolor=swatch, edgecolor='none',
                                 alpha=0.85))
        axes.text(x + 18, y + 5, name, fontsize=9, color=colours['node'],
                  ha='left', va='center', parse_math=False)
    return figure


def _patch_filled(x0, x1, top0, top1, thickness, shade) -> PathPatch:
    """An unsplit ribbon, filled rather than stroked so it meets its bars exactly."""
    return PathPatch(_ribbon_path(x0, x1, top0, top1, top0 + thickness, top1 + thickness),
                     facecolor=shade, edgecolor='none', alpha=0.42)


def _draw(sankey: Sankey, title: str, subtitle: str, theme: str, split: str, unit: str,
          intervals=None, link_intervals=None):
    return render(sankey.nodes, sankey.links,
                  assign_columns(list(sankey.nodes), sankey.links),
                  title, subtitle, theme, intervals=intervals, roles=sankey.roles,
                  link_intervals=link_intervals, segments=sankey.segments,
                  segment_colours=sankey.band_colours or None,
                  legend=legend_of(sankey, split, unit) or None,
                  names=sankey.names, node_colours=sankey.node_colours)


# =============================================================================
# 7. FIGURES
# =============================================================================

def _which(shows: str, of_many: int) -> str:
    if of_many > 1:
        return f'{shows} — one of {of_many} in this run. '
    return f'{shows}. ' if shows else ''


def _reading(mode: str, split: str) -> str:
    if mode != 'process':
        return 'Bars are flows. '
    text = 'Bars are processes, components and outputs; ribbons are flows'
    if split in SPLIT_WORDS:
        text += f', banded by {SPLIT_WORDS[split]}'
        if split == 'component_material':
            text += ' (colour = component, shade = alloy)'
    return text + '. '


def figure_for(case: str, edges, flows, element: str | None, unit: str, theme: str,
               shows: str = '', of_many: int = 1, roles: dict[str, str] | None = None,
               names: dict[str, str] | None = None,
               processes: dict[str, str] | None = None, mode: str = 'process',
               split: str | None = None):
    """
    One deterministic Sankey: the whole system (`element` None), banded by
    `split` (default `figures.sankey_split`), or one resource on its own.
    """
    split = (split or split_mode()) if element is None else 'none'
    sankey = None
    if mode == 'process':
        sankey = process_sankey(flows, element, split, processes, roles)
    if sankey is None:
        mode = 'flow'
        sankey = flow_sankey(edges, flows, element, split, names, roles)
    if sankey is None:
        return None

    case_disp = plain_label(case)
    which, reading = _which(shows, of_many), _reading(mode, split)
    if element:
        depth = max((layer_holding(frame, element) for frame in flows.values()
                     if frame is not None and len(frame)), default='Layer 3')
        title = (f'{case_disp} — {plain_label(element, "material")} '
                 f'through the recovery system (deterministic)')
        subtitle = (f'{which}{reading}Single-value mode solve; {depth} rows only. '
                    f'Mass in {unit} ({sankey.counted}).')
    else:
        title = f'{case_disp} — material flows (deterministic)'
        legend_note = (f' Legend: mass entering, in {unit}.'
                       if sankey.segments else '')
        grey = (f' Grey: mass not broken down to that level.'
                if UNRESOLVED in sankey.band_colours else '')
        subtitle = (f'{which}{reading}Single-value mode solve. '
                    f'Mass in {unit} ({sankey.counted}).{legend_note}{grey}')
    return _draw(sankey, title, subtitle, theme, split, unit)


def figure_detailed(case: str, edges, flows, level: str, unit: str, theme: str,
                    shows: str = '', of_many: int = 1,
                    roles: dict[str, str] | None = None,
                    names: dict[str, str] | None = None,
                    processes: dict[str, str] | None = None,
                    mode: str = 'process'):
    """The whole system banded a particular way: `figure_for` with `split`."""
    return figure_for(case, edges, flows, None, unit, theme, shows=shows,
                      of_many=of_many, roles=roles, names=names,
                      processes=processes, mode=mode, split=level)


def draws_for(run, flow: str, resource: str | None, year) -> np.ndarray | None:
    """
    The draws behind one flow, for one resource, in one year: rows summed PER
    DRAW (the interval of a sum is not the sum of intervals), at the
    shallowest depth (`shallowest_of`).
    """
    keys = run.keys
    same_year = keys['Year'].astype(str).to_numpy() == str(year)
    is_flow = (keys['Stock/Flow ID'] == flow).to_numpy()
    here = np.flatnonzero(is_flow & same_year)
    if not here.size:
        return None
    rows = here[shallowest_of(keys.iloc[here], resource).to_numpy()]
    if not rows.size:
        return None
    return run.values[rows].sum(axis=0)


def _monte_carlo_pieces(run, flow_ids, resource, year, cut: set[str]) -> dict[str, list[Piece]]:
    """Each flow's draws as pieces: whole, or one per component if it leaves `cut`."""
    keys = run.keys
    same_year = keys['Year'].astype(str).to_numpy() == str(year)
    depths = depth_of(keys).to_numpy()
    layer2 = (keys['Layer 2'].astype(str).replace('nan', '').to_numpy()
              if 'Layer 2' in keys.columns else None)
    pieces = {}
    for flow in flow_ids:
        whole = draws_for(run, flow, resource, year)
        if whole is None or float(whole.mean()) <= 1e-12:
            continue
        match = FLOW_ID.match(str(flow))
        if not (match and match['a'] in cut and layer2 is not None):
            pieces[flow] = [Piece(None, float(whole.mean()), draws=whole)]
            continue
        here = np.flatnonzero(same_year & (keys['Stock/Flow ID'] == flow).to_numpy())
        flow_pieces, covered = [], np.zeros_like(whole)
        for component in sorted({c for c in layer2[here] if c}):
            mine = here[layer2[here] == component]
            if resource is None:
                rows = mine[depths[mine] == depths[mine].min()]
            else:
                rows = mine[shallowest_of(keys.iloc[mine], resource).to_numpy()]
            if not rows.size:
                continue
            drawn = run.values[rows].sum(axis=0)
            if float(drawn.mean()) > 1e-12:
                flow_pieces.append(Piece(component, float(drawn.mean()), draws=drawn))
                covered = covered + drawn
        rest = whole - covered
        if float(rest.mean()) > 1e-9 * float(whole.mean()):
            flow_pieces.append(Piece(UNRESOLVED, float(rest.mean()), draws=rest))
        pieces[flow] = flow_pieces or [Piece(None, float(whole.mean()), draws=whole)]
    return pieces


def figure_for_draws(case: str, run, tcs, element: str | None, unit: str,
                     theme: str, year, shows: str = '', of_many: int = 1,
                     mode: str | None = None):
    """
    The Sankey from the Monte Carlo: ribbon widths are MEANS (means add, so
    every bar still balances), each ribbon and bar carries its 95% interval.
    One year out of the run, and not banded by alloy -- a band per alloy per
    halo would be unreadable; the deterministic total.png has the alloys.

    With processes as bars every ribbon is one flow (or one component of it),
    so its draws are exact: nothing inferred, nothing omitted.
    """
    from src.rest import flow_roles
    case_folder = getattr(run, 'case', '') or ''
    roles = flow_roles(case_folder) if case_folder else None
    mode = mode or node_mode()
    flow_ids = list(dict.fromkeys(list(tcs['Input_FlowID']) + list(tcs['Output_FlowID'])))
    which = _which(shows, of_many)
    what = plain_label(element, 'material') if element else 'all materials'
    title = f'{plain_label(case)} — {what} through the recovery system, {year}'
    halo = ('Inner band width shows the 95% lower bound (P2.5) and outer band the '
            '95% upper bound (P97.5); expected mass and [P2.5 – P97.5] beside each bar.')

    if mode == 'process':
        keys = run.keys
        same_year = keys['Year'].astype(str).to_numpy() == str(year)
        depths = depth_of(keys)
        flow_depths = {}
        for flow in flow_ids:
            here = same_year & (keys['Stock/Flow ID'] == flow).to_numpy()
            if here.any():
                flow_depths[flow] = int(depths[here].min())
        stage = component_stage(flow_depths, _components_setting())
        split_up = processes_by_component(flow_ids, stage, _by_component_setting())
        cut = ({stage} if stage else set()) | split_up
        pieces = _monte_carlo_pieces(run, flow_ids, element, year, cut)
        sankey = assemble(pieces, process_names(case_folder), roles,
                          stage=stage, by_component=split_up)
        if sankey is not None:
            _colour(sankey, 'none')
            intervals = {bar: tuple(float(x) for x in np.percentile(arr, [2.5, 97.5]))
                         for bar, arr in sankey.node_draws.items()}
            link_intervals = {pair: tuple(float(x) for x in np.percentile(arr, [2.5, 97.5]))
                              for pair, arr in sankey.link_draws.items()}
            subtitle = (f'{which}{_reading("process", "none")}Monte Carlo '
                        f'({run.values.shape[1]:,} model runs; mass in {unit}, '
                        f'{sankey.counted}). {halo}')
            return _draw(sankey, title, subtitle, theme, 'none', unit,
                         intervals=intervals, link_intervals=link_intervals)

    return _flow_figure_for_draws(run, tcs, element, unit, theme, year, roles,
                                  title, which, halo, case_folder)


def _flow_figure_for_draws(run, tcs, element, unit, theme, year, roles, title,
                           which, halo, case_folder):
    """
    The Monte Carlo Sankey with flows as bars (`sankey_nodes = 'flow'`).

    EDGES COME FROM THEIR TARGET: a transfer s -> t carrying resource r is r's
    whole content of t when nothing else feeds it. Where several sources feed
    one target, an edge is closed by mass balance if it is the last unknown
    at its source or target; anything still open is dropped, and counted.
    """
    nodes, intervals, node_draws = {}, {}, {}
    for flow in dict.fromkeys(list(tcs['Input_FlowID']) + list(tcs['Output_FlowID'])):
        drawn = draws_for(run, flow, element, year)
        if drawn is None or float(drawn.mean()) <= 1e-12:
            continue
        node_draws[flow] = drawn
        nodes[flow] = float(drawn.mean())
        low, high = np.percentile(drawn, [2.5, 97.5])
        intervals[flow] = (float(low), float(high))

    pairs = [(s, t) for s, t in dict.fromkeys(zip(tcs['Input_FlowID'], tcs['Output_FlowID']))
             if s in nodes and t in nodes]
    inbound: dict[str, list[str]] = {}
    for source, target in pairs:
        inbound.setdefault(target, []).append(source)

    zero = np.zeros(run.values.shape[1])
    known: dict[tuple[str, str], np.ndarray] = {}
    open_: list[tuple[str, str]] = []
    for source, target in pairs:
        if len(inbound[target]) == 1:
            known[(source, target)] = node_draws[target]
            continue
        mine = tcs[(tcs['Input_FlowID'] == source) & (tcs['Output_FlowID'] == target)]
        wanted = {str(r) for r in mine['TC_target_key'] if str(r)}
        if element is not None:
            wanted &= {element}
        total, shared = zero.copy(), False
        for resource in sorted(wanted):
            feeders = tcs[(tcs['Output_FlowID'] == target)
                          & (tcs['TC_target_key'].astype(str) == resource)]
            if feeders['Input_FlowID'].nunique() > 1:
                shared = True
                break
            drawn = draws_for(run, target, resource, year)
            if drawn is not None:
                total = total + drawn
        if shared:
            open_.append((source, target))
        else:
            known[(source, target)] = total

    changed = True
    while changed and open_:
        changed, still = False, []
        for source, target in open_:
            if len([1 for s, _ in open_ if s == source]) == 1:
                out = sum((a for (s, _), a in known.items() if s == source), zero.copy())
                known[(source, target)] = np.maximum(0.0, node_draws[source] - out)
                changed = True
            elif len([1 for _, t in open_ if t == target]) == 1:
                into = sum((a for (_, t), a in known.items() if t == target), zero.copy())
                known[(source, target)] = np.maximum(0.0, node_draws[target] - into)
                changed = True
            else:
                still.append((source, target))
        open_ = still

    links, link_intervals = [], {}
    for pair, drawn in known.items():
        if float(drawn.mean()) > 1e-12:
            links.append((*pair, float(drawn.mean())))
            link_intervals[pair] = tuple(float(x) for x in np.percentile(drawn, [2.5, 97.5]))
    if not links:
        return None
    sankey = Sankey(nodes=nodes, links=links, names=flow_names(nodes, case_folder),
                    roles=dict(roles or {}),
                    counted=f'{len(nodes)} flows, {len(links)} transfers')
    note = f' {len(open_)} transfer(s) omitted.' if open_ else ''
    subtitle = (f'{which}Bars are flows. Monte Carlo ({run.values.shape[1]:,} model runs; '
                f'mass in {unit}, {sankey.counted}). {halo}{note}')
    return _draw(sankey, title, subtitle, theme, 'none', unit,
                 intervals=intervals, link_intervals=link_intervals)


# =============================================================================
# 8. STAGE 03 ENTRY POINT
# =============================================================================

def draw(folder: str | None = None, params: Params | None = None,
         tables: dict | None = None) -> None:
    """
    Draw every deterministic Sankey for one case into
    <figures>/<case>/deterministic/ (kept apart from stage 04's Monte Carlo
    Sankeys, which would otherwise overwrite them):

        total.<fmt>              the whole system, banded by `figures.sankey_split`
        <resource>.<fmt>         one per resource, if `figures.element_figures`
        total_by_<level>.<fmt>   extra bandings named in `figures.sankey_detail`
    """
    params = params or current()
    folder = folder or params.run.data_folder
    unit = unit_drawn(params)
    shows, of_many = chosen_entry(folder, tables, params.run.scenario)
    edges, flows = replay(folder, tables, params.run.scenario)
    case = os.path.basename(folder.rstrip('/'))

    from src.rest import flow_roles
    roles = flow_roles(folder)
    processes = process_names(folder)
    names = flow_names(flows, folder)
    mode = node_mode(params)
    split = split_mode(params)

    # THE RESOURCES THIS STUDY IS ABOUT (`figures.resources`), at whatever depth
    # each sits -- a case can mix depths, and picking one layer for it silently
    # dropped copper, aluminium and steel from the traction motor (2026-09-25).
    resources = [None]
    if params.figures.element_figures:
        wanted = tuple(params.figures.resources or ())
        found = sorted({r for frame in flows.values() for r in resource_of(frame).unique() if r})
        resources += [r for r in found if r in wanted] or found

    print(f'{folder}: {len(flows)} flows, {len(edges)} transfers, showing {shows}'
          + (f' of {of_many} combinations' if of_many > 1 else ''))
    root = folder_for(params.figures.out_dir, folder, params.run.scenario)
    target = os.path.join(root, 'deterministic')

    jobs = [(resource or 'total', resource, None) for resource in resources]
    jobs += [(f'total_by_{level}', None, level) for level in detail_levels(params)
             if level != split]

    import matplotlib.pyplot as plt
    written = []
    for stem, resource, level in jobs:
        figure = figure_for(case, edges, flows, resource, unit, params.figures.theme,
                            shows=shows, of_many=of_many, roles=roles, names=names,
                            processes=processes, mode=mode,
                            split=level or split)
        if figure is None:
            continue
        for path in write(figure, target, stem, params.figures.enabled(),
                          params.figures.dpi, essential=True):
            print(f'  wrote {path}')
            written.append(path)
        plt.close(figure)

    from src.figure_style import report_sweep
    report_sweep(root, 'flow diagrams', written)
