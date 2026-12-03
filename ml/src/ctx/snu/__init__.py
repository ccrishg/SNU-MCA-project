"""Ingestion and labeling of SNU's own recordings (T8, Cristina).

The recordings from 12/03 carry no annotations, so the place labels come from
`data/sessions.csv` (column `room_detail`). room_detail -> place class map:

    SNUcommons            -> lecture
    cafeteria             -> cafeteria
    parking               -> parking
    biblioteca 7a planta  -> library

There are no recordings of the `other` class (hallways, outdoors, bus).
"""
