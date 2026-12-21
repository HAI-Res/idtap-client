import os
import sys
sys.path.insert(0, os.path.abspath('.'))

import json
import pytest
import responses

from idtap.client import SwaraClient

BASE = 'https://swara.studio/'


@responses.activate
def test_start_transcription_sends_only_what_was_given():
    client = SwaraClient(auto_login=False)
    responses.post(BASE + 'api/transcribe', json={'jobId': 'j1', 'queuedAhead': 0})
    assert client.start_transcription('r1', model='student', tonic=220.0, voice='F', lam=0.05) == 'j1'
    assert json.loads(responses.calls[0].request.body) == {
        'recordingId': 'r1', 'model': 'syllable-refiner', 'voice': 'F', 'separate': True, 'tonic': 220.0, 'lam': 0.05}   # the old id is still taken


@responses.activate
def test_model_ids_and_language():
    client = SwaraClient(auto_login=False)
    responses.post(BASE + 'api/transcribe', json={'jobId': 'j1', 'queuedAhead': 0})
    client.start_transcription('r1', model='syllable-refiner', tonic=220.0, language='yue-jyutping')
    client.start_transcription('r1', model='rg_world_tx')
    client.start_transcription('r1', model='hindustani-lm-rl')
    sent = [json.loads(c.request.body) for c in responses.calls]
    assert sent[0]['model'] == 'syllable-refiner' and sent[0]['language'] == 'yue-jyutping'
    assert sent[1]['model'] == sent[2]['model'] == 'hindustani-lm-rl' and 'language' not in sent[1]
    with pytest.raises(ValueError):
        client.start_transcription('r1', model='syllable-refiner', tonic=220.0, language='klingon')
    with pytest.raises(ValueError):
        client.start_transcription('r1', model='syllable-refiner')    # no tonic


def test_start_transcription_checks_arguments():
    client = SwaraClient(auto_login=False)
    with pytest.raises(ValueError):
        client.start_transcription('r1', model='nope')
    with pytest.raises(ValueError):
        client.start_transcription('r1', model='student')          # no tonic
    with pytest.raises(ValueError):
        client.start_transcription('r1', model='rg_world_tx', voice='X')
    with pytest.raises(ValueError):
        client.transcribe('r1', where='moon')
    with pytest.raises(ValueError):
        client.transcribe(where='server')


@responses.activate
def test_transcribe_on_the_server_polls_then_returns_the_piece():
    client = SwaraClient(auto_login=False)
    responses.post(BASE + 'api/transcribe', json={'jobId': 'j1'})
    job = BASE + 'api/transcribe/j1'
    responses.get(job, json={'status': 'queued', 'events': []})
    responses.get(job, json={'status': 'running', 'events': [{'event': 'phase', 'phase': 'separate'}]})
    responses.get(job, json={'status': 'done', 'pieceId': 'p1',
                             'events': [{'event': 'phase', 'phase': 'separate'}, {'event': 'done'}]})
    responses.get(BASE + 'api/user', json={'waiverAgreed': True})
    responses.get(BASE + 'api/transcription/p1', json={'_id': 'p1'})
    seen = []
    piece = client.transcribe('r1', model='rg_world_tx', on_event=seen.append, poll_s=0)
    assert piece == {'_id': 'p1'}
    assert [e['event'] for e in seen] == ['phase', 'done']        # each event once


@responses.activate
def test_transcribe_raises_on_failure():
    client = SwaraClient(auto_login=False)
    responses.post(BASE + 'api/transcribe', json={'jobId': 'j1'})
    responses.get(BASE + 'api/transcribe/j1', json={'status': 'failed', 'error': {'code': 'audio', 'message': 'no singing found'}})
    with pytest.raises(RuntimeError, match='no singing found'):
        client.transcribe('r1', model='rg_world_tx', poll_s=0)


def test_local_needs_the_engine_package():
    client = SwaraClient(auto_login=False)
    with pytest.raises(ValueError):
        client.transcribe(where='local')
    sys.modules.pop('idtap_transcribe', None)
    try:
        import idtap_transcribe  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match='idtap-transcribe'):
            client.transcribe(where='local', audio_path='x.wav', model='student', tonic=220.0)


def test_stage_without_credentials_or_uploads():
    items = [dict(recording_id=f"local{i}", tonic=220, language="yue-jyutping") for i in range(112)]
    staged = SwaraClient.prepare_transcription_batch(items, inherit_permissions=True)
    assert staged["inheritPermissions"] is True and len(staged["items"]) == 112
    assert staged["items"][0] == dict(recordingId="local0", tonic=220, language="yue-jyutping",
                                       voice="M", separate=True, model="syllable-refiner")
    client = SwaraClient(auto_login=False)
    with pytest.raises(ValueError, match="catalog keys"):
        client.start_transcription_batch(items)
    for bad in ([], items * 2, items[:1] * 2, [dict(items[0], gpus=4)], [dict(items[0], tonic=float("nan"))],
                [dict(items[0], separate="false")], [dict(items[0], model="hindustani-lm-rl")]):
        with pytest.raises(ValueError):
            SwaraClient.prepare_transcription_batch(bad)


@responses.activate
def test_batch_lifecycle():
    client = SwaraClient(auto_login=False)
    url = BASE + "api/transcribe/batch"
    batch = "b" * 24
    responses.post(url, json={"batchId": batch, "jobIds": ["j1"]})
    responses.get(url + "/" + batch, json={"jobs": [{"status": "running"}]})
    responses.post(url + "/" + batch + "/cancel", json={"jobs": [{"status": "cancelled"}]})
    responses.get(BASE + "api/transcribe/workers", json={"workers": []})
    item = dict(recording_id="a"*24, voice="F", tonic=220, language="yue-jyutping")
    assert client.start_transcription_batch([item])["batchId"] == batch
    assert json.loads(responses.calls[0].request.body)["inheritPermissions"] is False
    assert client.get_transcription_batch(batch)["jobs"][0]["status"] == "running"
    assert client.cancel_transcription_batch(batch)["jobs"][0]["status"] == "cancelled"
    assert client.get_transcription_workers() == {"workers": []}
