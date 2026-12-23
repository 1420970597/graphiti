"""Authored source for the public synthetic business fixtures.

Every institution, person, place, exhibit, and number in this module is invented
for the fixture set. It contains no real corpus text, customer data, or
privacy-sensitive information.
"""

from __future__ import annotations

from typing import Any

FIXTURE_SET_ID = 'halcyon-ridge-observatory'
FIXTURE_SET_TITLE = 'Halcyon Ridge Observatory public fixtures'
FIXTURE_SET_SCHEMA_VERSION = 'public-fixtures.v1'
SOURCE_DECLARATION = (
    'Original fictional content authored for the Graphiti public fixture set. '
    'The institution, people, places, exhibits, and measurements are invented; '
    'no third-party text, real corpus, or privacy-sensitive data is included.'
)

PDF_AUTHOR = 'Graphiti public fixtures'
PDF_CREATOR = 'examples.business_public_fixtures'
PDF_CREATION_DATE = 'D:20260101000000Z'
PDF_MOD_DATE = 'D:20260101000000Z'
PDF_PAGE_WIDTH = 595
PDF_PAGE_HEIGHT = 842

SHARED_ENTITIES = (
    'Halcyon Ridge Observatory',
    'Ilse Marchetti',
    'Meridian Prism',
    'Brackwater Hollow',
)

GALLERY_PLAQUE_TITLE = 'Halcyon Ridge Observatory - North Gallery instrument label'
GALLERY_PLAQUE_HEADING = 'North Gallery - instrument label 7'
GALLERY_PLAQUE_PARAGRAPHS = (
    'The Meridian Prism, installed in 2011, splits evening light into a fan of colour '
    'across the brass scale. Curator Ilse Marchetti calls it "a patient instrument for '
    'impatient skies".',
    'Visitors may compare the Prism with the Tidal Orrery in the adjoining hall. Both '
    'instruments were catalogued for Brackwater Hollow in 2012, and the Halcyon Ridge '
    'Observatory keeps one reading copy of each handbook in the reading room.',
)

ARCHIVE_NOTE_TITLE = 'Halcyon Ridge Observatory - reading room archive note'
ARCHIVE_NOTE_HEADING = 'Reading room - archive note 14'
ARCHIVE_NOTE_PARAGRAPHS = (
    'In 1998 the Aurora Clock entered the collection under curator Ilse Marchetti. Its '
    'handbook travelled to the Brackwater Hollow depot and returned in 2004 with two '
    'water-stained plates.',
    'The Meridian Prism shares an accession series with the Clock; both are listed in '
    'the transfer ledger kept at the Halcyon Ridge Observatory reading room, and both '
    'remain available to visiting researchers.',
)

TABLE_TITLE = 'Halcyon Ridge Observatory - collection transfer ledger'
TABLE_HEADER = ('Item', 'Gallery', 'Year', 'Condition')
TABLE_ROWS = (
    ('Aurora Clock', 'North Gallery', '1998', 'stable'),
    ('Tidal Orrery', 'East Hall', '2003', 'stable'),
    ('Meridian Prism', 'North Gallery', '2011', 'fragile'),
    ('Comet Card', 'Archive Room', '2016', 'stable'),
    ('Quiet Sun Model', 'West Hall', '2021', 'stable'),
)
TABLE_NOTE = (
    'The ledger is fictional. Rows describe a transfer between gallery stores, and the '
    'grid is drawn as ruled lines so the table finder sees real cell borders instead of '
    'inferred columns.'
)

CHART_TITLE = 'Quarterly visitors at Halcyon Ridge Observatory, 2026'
CHART_SERIES = (
    ('Q1', 1240),
    ('Q2', 1685),
    ('Q3', 2104),
    ('Q4', 1542),
)
CHART_CAPTION = (
    'The bars are invented for this fixture and are not measurements. Labels name each '
    'quarter, values sit above the bars, and the vertical axis counts visitors per '
    'quarter.'
)

SCAN_TITLE = 'Halcyon Ridge Observatory - reading room accession slip'
SCAN_LINES = (
    'HALCYON RIDGE OBSERVATORY',
    'Reading room - accession slip',
    'Curator: Ilse Marchetti',
    'Received: Meridian Prism, crate 14',
    'Condition: stable; glass cleaned',
    'Filed by: Tomas Ardent',
)


def scan_transcription() -> str:
    """Return the transcription rendered into the raster-only scan page."""

    return '\n'.join(SCAN_LINES)


SCENARIO_TEMPLATE_ID = '6f1c2b40-9a2e-4d51-9e2f-7a4c5d6e7f01'
SCENARIO_INSTANCE_ID = '8b3d4c52-1e6f-4a70-8c91-0d2e3f4a5b62'

SCENARIO_TEMPLATE: dict[str, Any] = {
    'template_id': SCENARIO_TEMPLATE_ID,
    'name': 'Halcyon Ridge reading-room shift',
    'description': (
        'Plan one public reading-room shift at the fictional Halcyon Ridge '
        'Observatory. All values are synthetic fixture data.'
    ),
    'initial_situation': {
        'time': '2026-03-14T09:00:00Z',
        'location': 'Halcyon Ridge Observatory, Brackwater Hollow',
        'active_force_ids': ['catalog-team', 'visitor-services'],
    },
    'forces': [
        {
            'id': 'catalog-team',
            'name': 'Catalog team',
            'count': 4,
            'strength': 'two archivists and two volunteers',
            'units': [
                {'id': 'catalog-unit-a', 'name': 'Archive table A', 'count': 2},
            ],
        },
        {
            'id': 'visitor-services',
            'name': 'Visitor services',
            'count': 3,
            'strength': 2,
        },
    ],
    'objectives': [
        'Open the reading room by 09:30.',
        'Finish the Meridian Prism accession entry.',
    ],
    'constraints': [
        'Do not remove items from the North Gallery cases.',
    ],
    'parameters': {
        'season': 'early spring',
        'valid_from': '2026-03-14T09:00:00Z',
        'valid_to': '2026-03-14T17:00:00Z',
        'reading_room_capacity': 40,
    },
    'source_reference': 'examples/business_public_fixtures (fictional institution)',
}

SCENARIO_INSTANCE: dict[str, Any] = {
    'scenario_id': SCENARIO_INSTANCE_ID,
    'template_id': SCENARIO_TEMPLATE_ID,
    'template_version': 1,
    'graph_scope': 'public-fixtures-halcyon-ridge',
    'input_parameters': {
        'shift_date': '2026-03-14',
        'expected_visitors': 130,
    },
    'overrides': {
        'initial_situation': {'weather': 'light rain'},
        'objectives': ['Open the reading room by 09:30.'],
    },
}

SCENARIO_TEMPLATE_REJECTED_DANGLING_REFERENCE: dict[str, Any] = {
    'name': 'Halcyon Ridge shift with a dangling force reference',
    'description': (
        'Expected to be rejected: initial_situation.force_ids names a force '
        'that the request does not define.'
    ),
    'initial_situation': {'force_ids': ['catalog-team', 'restoration-team']},
    'forces': [{'id': 'catalog-team', 'name': 'Catalog team', 'count': 2}],
}
