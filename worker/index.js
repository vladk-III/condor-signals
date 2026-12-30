/** Timer, API and website for Condor Signals. See wrangler.jsonc for the settings. */

const STAGES = ['morning', 'quotes', 'close'];
const FILES = { '/api/today': 'today', '/api/performance': 'performance' };

function github(env, path, init = {}) {
  return fetch(`https://api.github.com/repos/${env.GITHUB_REPO}/${path}`, {
    ...init,
    headers: {
      Authorization: `Bearer ${env.GITHUB_TOKEN}`,
      Accept: 'application/vnd.github+json',
      'User-Agent': 'condor-signals',
      ...init.headers,
    },
  });
}

const json = (data, status = 200) => Response.json(data, { status, headers: { 'Cache-Control': 'no-store' } });

async function startStage(env, stage) {
  const res = await github(env, 'actions/workflows/pipeline.yml/dispatches', {
    method: 'POST',
    body: JSON.stringify({ ref: 'main', inputs: { stage } }),
  });
  if (!res.ok) throw new Error(`GitHub refused to start the run (${res.status}): ${await res.text()}`);
}

/** Which stage a timer tick means, given the wall clock in New York. */
export function stageFor(date) {
  const hour = Number(
    new Intl.DateTimeFormat('en-US', { timeZone: 'America/New_York', hour: 'numeric', hourCycle: 'h23' }).format(date)
  );
  return { 10: 'morning', 16: 'close' }[hour] ?? null;
}

async function passcodeOk(request, env) {
  if (!env.APP_PASSCODE) return false;
  const given = (request.headers.get('Authorization') ?? '').replace(/^Bearer /, '');
  const digest = async (s) => new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)));
  const [a, b] = await Promise.all([digest(given), digest(env.APP_PASSCODE)]);
  return a.reduce((diff, byte, i) => diff | (byte ^ b[i]), 0) === 0;
}

async function latestRun(env) {
  const res = await github(env, 'actions/workflows/pipeline.yml/runs?per_page=1');
  if (!res.ok) throw new Error(`GitHub status check failed (${res.status})`);
  const run = (await res.json()).workflow_runs?.[0];
  return run ? { status: run.status, conclusion: run.conclusion, started_at: run.created_at } : null;
}

async function downloadApk(env) {
  const latest = await github(env, 'releases/latest');
  if (!latest.ok) return new Response('The Android app has not been built yet.', { status: 404 });
  const asset = (await latest.json()).assets.find((a) => a.name.endsWith('.apk'));
  if (!asset) return new Response('The latest release has no Android app.', { status: 404 });
  // GitHub redirects to signed storage, which rejects our token -- follow by hand.
  const hop = await github(env, `releases/assets/${asset.id}`, {
    redirect: 'manual',
    headers: { Accept: 'application/octet-stream' },
  });
  const file = hop.headers.get('Location') ? await fetch(hop.headers.get('Location')) : hop;
  if (!file.ok) return new Response('Could not fetch the Android app.', { status: 502 });
  return new Response(file.body, {
    headers: {
      'Content-Type': 'application/vnd.android.package-archive',
      'Content-Disposition': 'attachment; filename="condor-signals.apk"',
    },
  });
}

async function api(request, env, path) {
  if (!(await passcodeOk(request, env))) return json({ error: 'Wrong passcode.' }, 401);

  if (request.method === 'GET' && FILES[path]) {
    const res = await github(env, `contents/app/${FILES[path]}.json?ref=data`, {
      headers: { Accept: 'application/vnd.github.raw+json' },
    });
    if (res.status === 404) return json({ error: 'No results yet. Run the models first.' }, 404);
    if (!res.ok) return json({ error: `GitHub returned ${res.status}.` }, 502);
    return new Response(res.body, { headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' } });
  }
  if (request.method === 'GET' && path === '/api/status') return json({ run: await latestRun(env) });
  if (request.method === 'POST' && path === '/api/run') {
    const { stage } = await request.json().catch(() => ({}));
    if (!STAGES.includes(stage)) return json({ error: 'Unknown stage.' }, 400);
    const run = await latestRun(env);
    if (run && run.status !== 'completed') return json({ error: 'A run is already in progress.' }, 409);
    await startStage(env, stage);
    return json({ started: stage }, 202);
  }
  return json({ error: 'Not found.' }, 404);
}

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    try {
      if (pathname === '/download') return await downloadApk(env);
      if (pathname.startsWith('/api/')) return await api(request, env, pathname);
    } catch (err) {
      console.error(err);
      return json({ error: err.message }, 502);
    }
    return env.ASSETS.fetch(request);
  },

  async scheduled(event, env) {
    const stage = stageFor(new Date(event.scheduledTime));
    if (stage) await startStage(env, stage);
  },
};
