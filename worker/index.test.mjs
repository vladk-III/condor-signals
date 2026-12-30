import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import worker, { stageFor } from './index.js';

const env = { GITHUB_REPO: 'me/app', GITHUB_TOKEN: 'gh', APP_PASSCODE: 'secret', ASSETS: { fetch: () => new Response('site') } };
let calls, replies;
beforeEach(() => {
  calls = [];
  replies = {};
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url, ...init });
    const key = Object.keys(replies).find((k) => url.includes(k));
    return key ? replies[key]() : new Response(null, { status: 204 });
  };
});
const call = (path, { code = 'secret', ...init } = {}) =>
  worker.fetch(new Request(`https://x.dev${path}`, { ...init, headers: { Authorization: `Bearer ${code}` } }), env);
const dispatches = () => calls.filter((c) => c.url.endsWith('/dispatches')).map((c) => JSON.parse(c.body).inputs.stage);

test('the timer fires once a day at 10:00 and 16:20 ET, summer and winter', () => {
  for (const day of ['2026-07-01', '2026-12-29']) {
    assert.deepEqual(
      ['14:00', '15:00', '20:20', '21:20'].map((t) => stageFor(new Date(`${day}T${t}:00Z`))).filter(Boolean),
      ['morning', 'close']
    );
  }
});

test('a wrong or missing passcode reaches nothing', async () => {
  assert.equal((await call('/api/today', { code: 'nope' })).status, 401);
  assert.equal((await call('/api/run', { code: '', method: 'POST', body: '{"stage":"morning"}' })).status, 401);
  const open = await worker.fetch(new Request('https://x.dev/api/today'), { ...env, APP_PASSCODE: undefined });
  assert.equal(open.status, 401);
  assert.equal(calls.length, 0);
});

test('results come from the data branch', async () => {
  replies['contents/app/today.json?ref=data'] = () => Response.json({ data_date: '2026-12-29' });
  assert.deepEqual(await (await call('/api/today')).json(), { data_date: '2026-12-29' });
});

test('run starts a stage, but not twice and not an unknown one', async () => {
  replies['runs?per_page=1'] = () => Response.json({ workflow_runs: [{ status: 'completed' }] });
  assert.equal((await call('/api/run', { method: 'POST', body: '{"stage":"quotes"}' })).status, 202);
  assert.equal((await call('/api/run', { method: 'POST', body: '{"stage":"rm"}' })).status, 400);
  replies['runs?per_page=1'] = () => Response.json({ workflow_runs: [{ status: 'in_progress' }] });
  assert.equal((await call('/api/run', { method: 'POST', body: '{"stage":"morning"}' })).status, 409);
  assert.deepEqual(dispatches(), ['quotes']);
});

test('the APK download does not leak the token to storage', async () => {
  replies['releases/latest'] = () => Response.json({ assets: [{ id: 7, name: 'a.apk' }] });
  replies['releases/assets/7'] = () => new Response(null, { status: 302, headers: { Location: 'https://storage/x' } });
  replies['storage/x'] = () => new Response('apk');
  assert.equal(await (await worker.fetch(new Request('https://x.dev/download'), env)).text(), 'apk');
  assert.equal(calls.at(-1).headers, undefined);
});
