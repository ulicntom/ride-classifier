# Bike Activity Classifier

Predicts which of my bikes (mountain, road or commute) a ride was done on, from the GPS track alone. It uses movement features such as speed, acceleration and turning, plus H3 map cells for where the ride went.

Built with Python and PyTorch, training on a Strava data export.

## Running it

```bash
pip install -r requirements.txt
python scripts/backfill_exports.py   # parse a Strava export into data/
python scripts/train_cli.py          # train and print metrics
pytest
```

Bike-to-class mapping is in [config/bike_config.json](config/bike_config.json).

## License

[MIT](LICENSE)
