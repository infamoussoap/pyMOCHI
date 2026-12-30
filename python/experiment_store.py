"""Atomic, versioned chain records on one computer or in Cloud Storage."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess


class Conflict(Exception):
    """Another worker published a newer generation of this chain."""


def open_store(location):
    if location.startswith('gs://'):
        return Bucket(location)

    return Local(location)


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def storage_client():
    """Use an explicitly selected local gcloud login or the host identity."""
    from google.cloud import storage
    from google.oauth2.credentials import Credentials

    account = os.environ.get('ZEITLIN_GCLOUD_ACCOUNT')

    if not account:
        return storage.Client()

    def refresh(request, scopes=None):
        cmd = ['gcloud', 'auth', 'print-access-token', '--quiet',
               '--account=' + account]
        token = subprocess.check_output(cmd, text=True, timeout=60).strip()

        if not token:
            raise RuntimeError('gcloud returned no access token')

        # Limit local caching. The client also refreshes on an HTTP 401.
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        return token, now + timedelta(minutes=10)

    credentials = Credentials(token=None, refresh_handler=refresh)
    return storage.Client(project=os.environ['GOOGLE_CLOUD_PROJECT'],
                          credentials=credentials)


class Local:
    """SQLite backend for rehearsals and multiple workers on one machine."""

    def __init__(self, directory):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / 'queue.sqlite3'

        with self.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS records
                          (name TEXT PRIMARY KEY, version INTEGER,
                           info TEXT, data BLOB)''')

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def list_jobs(self):
        with self.connect() as db:
            rows = db.execute("SELECT name,version,info FROM records "
                              "WHERE name LIKE 'jobs/%'")
            return {k[5:]: (v, json.loads(i)) for k, v, i in rows}

    def read(self, name, version=None):
        with self.connect() as db:
            row = db.execute('SELECT version,data FROM records WHERE name=?',
                             (name,)).fetchone()

        if row is None:
            raise FileNotFoundError(name)

        if version is not None and row[0] != version:
            raise Conflict(name)

        return row[1]

    def write(self, name, version, info, data):
        with self.connect() as db:
            if version == 0:
                result = db.execute(
                    'INSERT OR IGNORE INTO records VALUES (?,1,?,?)',
                    (name, json.dumps(info), data))
            else:
                result = db.execute(
                    'UPDATE records SET version=version+1, info=?, data=? '
                    'WHERE name=? AND version=?',
                    (json.dumps(info), data, name, version))

            if result.rowcount != 1:
                raise Conflict(name)

        return version + 1


class Bucket:
    """One Cloud Storage object per chain, updated by generation match.

    The lease, progress and checkpoint change together. An expired owner
    can never replace a successor's checkpoint, even after waking from sleep.
    """

    def __init__(self, location):
        from google.api_core import exceptions

        bucket, _, prefix = location[5:].partition('/')

        if not bucket or not prefix.strip('/'):
            raise ValueError('use gs://BUCKET/UNIQUE-RUN-NAME')

        self.bucket = storage_client().bucket(bucket)
        self.prefix = prefix.rstrip('/') + '/'
        self.errors = exceptions

    def list_jobs(self):
        prefix = self.prefix + 'jobs/'
        fields = 'nextPageToken,items(name,generation,metadata)'
        objects = self.bucket.list_blobs(prefix=prefix, fields=fields)

        return {b.name[len(prefix):]: (int(b.generation),
                                      json.loads(b.metadata['record']))
                for b in objects}

    def read(self, name, version=None):
        blob = self.bucket.blob(self.prefix + name)

        try:
            return blob.download_as_bytes(if_generation_match=version)
        except self.errors.NotFound as exc:
            raise FileNotFoundError(name) from exc
        except self.errors.PreconditionFailed as exc:
            raise Conflict(name) from exc

    def write(self, name, version, info, data):
        blob = self.bucket.blob(self.prefix + name)
        blob.metadata = {'record': json.dumps(info, separators=(',', ':'))}

        try:
            blob.upload_from_string(
                data, content_type='application/octet-stream',
                if_generation_match=version)
        except self.errors.PreconditionFailed as exc:
            raise Conflict(name) from exc

        return int(blob.generation)
