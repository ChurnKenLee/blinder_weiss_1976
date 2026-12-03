import marimo

__generated_with = "0.23.15"
app = marimo.App(width="full")


@app.cell
def _():
    import hashlib
    import json
    import os
    import shutil
    import time
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from urllib.error import HTTPError
    from urllib.parse import urlsplit
    from urllib.request import Request, urlopen

    import marimo as mo

    return (
        HTTPError,
        Path,
        Request,
        TemporaryDirectory,
        hashlib,
        json,
        mo,
        os,
        shutil,
        time,
        urlopen,
        urlsplit,
    )


@app.cell
def _(json, mo):
    _here = mo.notebook_dir()
    _spec = json.loads((_here / "measurement_spec.json").read_text())
    _first = _spec["design"]["first_survey_year"]
    _last = _spec["design"]["last_survey_year"]
    stem = f"cps_asec_{_first}_{_last}"
    _root = _here.parents[1]
    directory = _root / "data"
    env_file = _root / ".env"
    definition = {
        "description": f"{_spec['spec_id']} national ASEC {_first}–{_last}",
        "dataFormat": "csv",
        "dataStructure": {"rectangular": {"on": "P"}},
        "samples": {f"cps{year}_03s": {} for year in range(_first, _last + 1)},
        "variables": {name: {} for name in _spec["source"]["columns"]},
    }
    mo.md(f"""
    # Request the CPS ASEC extract

    **{_first}–{_last} · {len(definition["samples"])} national ASEC samples · all persons**

    {", ".join(f"`{name}`" for name in definition["variables"])}

    The notebook reads `IPUMS_API_KEY` from the project’s `.env` when you click the button.
    Requesting again resumes the saved extract. [IPUMS extract API](https://developer.ipums.org/docs/v2/workflows/create_extracts/microdata/)
    """)
    return definition, directory, env_file, stem


@app.cell
def _(mo):
    start = mo.ui.run_button(label="Request or resume extract")
    start  # noqa: B018
    return (start,)


@app.cell
def _(HTTPError, Request, env_file, json, mo, start, urlopen, urlsplit):
    from dotenv import dotenv_values

    mo.stop(not start.value)
    _key = (
        dotenv_values(env_file, interpolate=False).get("IPUMS_API_KEY") or ""
    ).strip()
    mo.stop(
        not _key,
        mo.md(
            "Set `IPUMS_API_KEY` in the project’s `.env` and click the button again."
        ),
    )

    def open_ipums(url, payload=None):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname != "api.ipums.org":
            raise ValueError("Expected an HTTPS URL from the IPUMS API.")
        body = json.dumps(payload).encode() if payload is not None else None
        request = Request(url, data=body, headers={"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", _key)
        try:
            return urlopen(request, timeout=120)
        except HTTPError as error:
            detail = error.read(2000).decode(errors="replace")
            raise RuntimeError(f"IPUMS returned HTTP {error.code}: {detail}") from error

    return (open_ipums,)


@app.cell
def _(definition, directory, json, mo, open_ipums, os, stem):
    import fcntl

    endpoint = "https://api.ipums.org/extracts"
    query = "?collection=cps&version=2"
    _receipt = directory / f"{stem}.request.json"
    directory.mkdir(exist_ok=True)
    _fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(_fd, fcntl.LOCK_EX)
        if _receipt.exists():
            _saved = json.loads(_receipt.read_text())
            if _saved["definition"] != definition:
                raise ValueError(
                    f"The saved request differs. Review {_receipt} before submitting."
                )
            number = _saved["number"]
        else:
            with open_ipums(endpoint + query, definition) as _response:
                number = json.load(_response)["number"]
            _temp = _receipt.with_suffix(".tmp")
            _temp.write_text(
                json.dumps({"number": number, "definition": definition}, indent=2)
                + "\n"
            )
            _temp.replace(_receipt)
    finally:
        os.close(_fd)
    mo.md(f"**CPS extract #{number}**")
    return endpoint, number, query


@app.cell
def _(endpoint, json, mo, number, open_ipums, query, time):
    with mo.status.spinner(title=f"Waiting for extract #{number}") as _spinner:
        while True:
            with open_ipums(f"{endpoint}/{number}{query}") as _response:
                _job = json.load(_response)
            _status = _job["status"]
            if _status == "completed":
                break
            if _status not in {"queued", "started", "produced"}:
                raise RuntimeError(f"Extract #{number} stopped with status {_status}.")
            _spinner.update(subtitle=f"{_status} · checking again in 30 seconds")
            time.sleep(30)
    links = _job["downloadLinks"]
    return (links,)


@app.cell
def _(
    Path,
    TemporaryDirectory,
    directory,
    hashlib,
    links,
    mo,
    number,
    open_ipums,
    shutil,
    stem,
):
    def _checksum(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    for _label, _suffix in (("ddiCodebook", ".xml"), ("data", ".csv.gz")):
        _link = links[_label]
        _target = directory / (stem + _suffix)
        if _target.exists():
            if _checksum(_target) != _link["sha256"]:
                raise ValueError(
                    f"Existing file differs from extract #{number}: {_target}"
                )
        else:
            with TemporaryDirectory(dir=directory) as _stage:
                _partial = Path(_stage) / _target.name
                with (
                    open_ipums(_link["url"]) as _source,
                    _partial.open("wb") as _output,
                ):
                    shutil.copyfileobj(_source, _output, length=1024 * 1024)
                if _checksum(_partial) != _link["sha256"]:
                    raise ValueError(f"Download checksum mismatch for {_target.name}")
                _partial.replace(_target)
    mo.md(f"""
    Verified `data/{stem}.csv.gz` and `data/{stem}.xml`.

    Build the empirical targets from the repository root with
    `Rscript code/r/build_targets.R data/{stem}.csv.gz`.
    """)
    return


if __name__ == "__main__":
    app.run()
