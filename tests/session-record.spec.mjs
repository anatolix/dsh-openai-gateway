/**
 * Recording conversations as DSH Sessions (`recordSessions: true`).
 *
 * The gateway is stateless and a client resends its whole history each time,
 * so "which Session does this request belong to" has to be answered from the
 * history alone. What is pinned here:
 *   1. nothing is recorded, and no session service is touched, unless asked;
 *   2. the first request of a conversation creates one Session holding the
 *      system prompt, the tools, the message and the model's answer;
 *   3. the next request appends only what is new, and the Session stays one.
 *      Every turn is closed at once — an answer's tool call gets an empty
 *      result — so the host never repairs the log as an interrupted one; the
 *      caller's real result then takes that place on the surface;
 *   4. the call log row carries the Session id, which is what the page links;
 *   5. another caller (`user`), or a history that is not a continuation,
 *      gets its own Session;
 *   6. a restart continues the same Session, from the index on disk;
 *   7. a Session someone has open in the host is written through the host,
 *      and the bookkeeping the host adds on opening does not split it;
 *   8. a Session that was continued in the host, or cannot be opened, is
 *      replaced by a new one holding the whole history, never corrupted;
 *   9. a session store that fails never fails the request;
 *  10. a streamed answer is recorded like a blocking one;
 *  11. a client that reports its history fills in its latest reply at once,
 *      without a model call or a call-log row, and its next request then
 *      appends only what is new; a history that continues nothing is ignored;
 *  12. a request that says `"store": false` is answered and logged, and neither
 *      it nor a history reported the same way is stored.
 *
 * Run:  node tests/session-record.spec.mjs
 *       DSH_PACKAGES=<…/node_modules/@deepseek-ai> node tests/session-record.spec.mjs
 *         additionally validates every recorded log with the host's own checks:
 *         the Session seed check and the stored-format reader a real store applies
 */
import { strict as assert } from 'node:assert'
import { mkdtempSync, realpathSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import http from 'node:http'

const KEY = 'sk-dsh-spec-sessions-0123456789'
const { apply } = await import(new URL('../index.js', import.meta.url).href)
const host = process.env.DSH_PACKAGES === undefined
  ? undefined
  : {
      ...(await import(pathToFileURL(join(process.env.DSH_PACKAGES, 'dsh-session/lib/index.js')).href)),
      ...(await import(pathToFileURL(join(process.env.DSH_PACKAGES, 'dsh-session-format-v3-to-v4/lib/index.js')).href)),
    }

/** An in-memory stand-in for the host's session store, with the contract the recorder relies on. */
function sessionStore() {
  const sessions = new Map()
  const store = { sessions, attached: [], snapshots: 0, owned: new Set(), failing: false, flushed: 0 }
  const handle = (id) => ({
    id,
    header: sessions.get(id).header,
    inheritedEventCount: 0,
    async append(events) {
      const log = sessions.get(id).events
      assert.equal(events[0].seq, log.length, 'an append must continue the stored log')
      events.forEach((event, offset) => assert.equal(event.seq, log.length + offset, 'seqs must be contiguous'))
      log.push(...structuredClone(events))
    },
    async flush() {},
    async read() { return { events: [...sessions.get(id).events] } },
    async close() {},
  })
  store.persistence = {
    async create(header) {
      if (store.failing) throw new Error('disk full')
      sessions.set(header.id, { header, events: [] })
      return handle(header.id)
    },
    async open(id, access) {
      assert.equal(access, 'write')
      if (!sessions.has(id) || store.owned.has(id)) throw new Error('not available')
      return handle(id)
    },
  }
  // What the host holds for a Session someone has open: it owns the log, and numbers appended events itself.
  store.live = {
    get(id) {
      if (!store.owned.has(id)) return undefined
      const log = sessions.get(id).events
      return {
        get seq() { return log.length },
        eventAt: (seq) => log[seq],
        append(inputs) {
          for (const [type, data, intent] of inputs) log.push(structuredClone({ type, data, ...intent, seq: log.length, time: Date.now() }))
        },
      }
    },
    async flush() { store.flushed += 1 },
  }
  store.workspaces = {
    async create(path) {
      return { path: realpathSync(path), attachSession: async (id) => { store.attached.push(id) } }
    },
  }
  store.cache = { coldSnapshot: () => { store.snapshots += 1 } }
  return store
}

let nextPort = 19440
/** Mount one gateway. Each request consumes the next scripted answer. */
function mount(config, answers, store, home = mkdtempSync(join(tmpdir(), 'gateway-sessions-'))) {
  process.env.DSH_HOME = home
  const port = nextPort++
  const webRoutes = new Map()
  let served = 0
  const stream = async function* () {
    for (const chunk of answers[Math.min(served++, answers.length - 1)]) yield chunk
    yield { type: 'finish', reason: { kind: 'stop' } }
  }
  const services = store === undefined
    ? {}
    : { sessionPersistence: store.persistence, workspaceRegistry: store.workspaces, sessionProjectionCache: store.cache, sessions: store.live }
  const asked = []
  const ctx = {
    llm: {
      listProviders: () => [{ id: 'fake', name: 'fake' }],
      listModels: async () => [{ id: 'm1', name: 'm1' }],
      prepareCall: async () => ({ config: {}, stream }),
    },
    get: (key) => {
      asked.push(key)
      if (key === 'webServer') return { register: (route) => { webRoutes.set(route.path, route.handler); return () => {} } }
      return services[key]
    },
    effect: () => {},
    on: () => () => {},
    logger: { warn: () => {}, error: () => {}, info: () => {} },
  }
  apply(ctx, { enabled: true, port, apiKey: KEY, ...config })
  return { port, webRoutes, asked, home }
}

function post(port, body, path = '/v1/chat/completions') {
  const payload = JSON.stringify(body)
  return new Promise((resolve, reject) => {
    const request = http.request(
      {
        host: '127.0.0.1', port, path, method: 'POST', timeout: 30_000,
        headers: { 'content-type': 'application/json', 'content-length': Buffer.byteLength(payload), authorization: `Bearer ${KEY}` },
      },
      (response) => {
        let text = ''
        response.setEncoding('utf8')
        response.on('data', (chunk) => { text += chunk })
        response.on('end', () => resolve({ status: response.statusCode, text }))
      },
    )
    request.on('error', reject)
    request.on('timeout', () => request.destroy(new Error('client timeout')))
    request.end(payload)
  })
}

function recentRows(webRoutes) {
  return new Promise((resolve, reject) => {
    const res = {
      headersSent: false,
      writeHead() { this.headersSent = true },
      end(payload) { resolve(JSON.parse(String(payload ?? '{}')).recent) },
      destroy() { reject(new Error('response destroyed')) },
    }
    webRoutes.get('/plugins/dsh-openai-gateway/status')({ method: 'GET', headers: { host: '127.0.0.1' }, url: '/plugins/dsh-openai-gateway/status' }, res)
  })
}

/** The row is linked just after the response ends, so give the write a moment. */
async function linkedRow(webRoutes) {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    const [row] = await recentRows(webRoutes)
    if (typeof row?.session === 'string') return row
    await new Promise((resolve) => setTimeout(resolve, 10))
  }
  return (await recentRows(webRoutes))[0]
}

const results = []
async function check(name, run) {
  try { await run(); results.push([true, name]) }
  catch (error) { results.push([false, `${name} — ${error.message}`]) }
}

const calls = (name, args, id = `call_${name}`) => [
  { type: 'tool-call-delta', index: 0, id, name, argumentsDelta: JSON.stringify(args) },
  { type: 'usage', usage: { inputTokens: 900, outputTokens: 20, totalTokens: 920 } },
]
const TOOLS = [{ type: 'function', function: { name: 'create', description: 'order', parameters: { type: 'object', properties: { plate: { type: 'string' } } } } }]
const SYSTEM = { role: 'system', content: 'You parse parking requests.' }
/** The assistant turn a client resends: the arguments re-serialized, as real clients do. */
const resent = (name, args, id = `call_${name}`) => ({
  role: 'assistant', content: null,
  tool_calls: [{ id, type: 'function', function: { name, arguments: JSON.stringify(args, null, 1) } }],
})
const reply = (id, text) => ({ role: 'tool', tool_call_id: id, content: text })
const ask = (messages, extra) => ({ model: 'fake/m1', tools: TOOLS, messages: [SYSTEM, ...messages], ...extra })
const types = (session) => session.events.map((event) => event.type)

function validate(store, { byHost = true } = {}) {
  for (const { events } of store.sessions.values()) assert.equal(events.at(-1).type, 'turn/end', 'a log ends inside an open turn')
  if (host === undefined || !byHost) return
  for (const [id, { header, events }] of store.sessions) {
    host.Session.create(id, structuredClone(events), header)
    host.restoreReleasedV4Artifact(
      { header: { ...header, delegationDepth: 0 }, inheritedEventCount: 0, events: structuredClone(events) },
      host.KNOWN_SESSION_EVENT_TYPES,
    )
  }
}

/** The messages the host would show and resend: the log's surface, after replacements. */
function surface(session) {
  const nodes = []
  for (const event of session.events) {
    if (event.surfaceOp === undefined) continue
    const message = event.type === 'user/message' ? event.data : event.data.message
    if (event.surfaceOp === 'append') nodes.push({ seq: event.seq, message })
    else nodes.splice(nodes.findIndex((node) => node.seq === event.surfaceOp.startSeq), 1, { seq: event.seq, message })
  }
  return nodes.map(({ message }) => [message.role, message.content.map((block) => block.text ?? block.name).join('')])
}

const FIRST = [{ role: 'user', content: 'Camry tomorrow' }]
const SECOND = [...FIRST, resent('create', { plate: null }), reply('call_create', 'Which plate?'), { role: 'user', content: 'A123BC777' }]
const SCRIPT = [calls('create', { plate: null }), calls('clarify', { plate: 'A123BC777' }), calls('list', {})]

await check('nothing is recorded unless asked', async () => {
  const store = sessionStore()
  const { port, webRoutes, asked } = mount({}, SCRIPT, store)
  assert.equal((await post(port, ask(FIRST))).status, 200)
  await new Promise((resolve) => setTimeout(resolve, 50))
  assert.equal(store.sessions.size, 0)
  assert.ok(!asked.includes('sessionPersistence'), 'the session store was looked up with recording off')
  assert.equal((await recentRows(webRoutes))[0].session, undefined)
})

await check('a conversation becomes one Session, and each request appends only what is new', async () => {
  const store = sessionStore()
  const { port, webRoutes } = mount({ recordSessions: true }, SCRIPT, store)

  assert.equal((await post(port, ask(FIRST, { user: 'telegram:1' }))).status, 200)
  const first = await linkedRow(webRoutes)
  assert.equal(store.sessions.size, 1)
  const session = store.sessions.get(first.session)
  assert.ok(session !== undefined, 'the call log row does not name the stored Session')
  assert.deepEqual(types(session), [
    'turn/start', 'step/start', 'session/title', 'request/context', 'request/header', 'system/message',
    'user/message', 'assistant/message', 'tool/call', 'tool/result', 'step/end', 'turn/end',
  ])
  const byType = (type) => session.events.filter((event) => event.type === type)
  assert.equal(byType('session/title')[0].data.title, 'telegram:1 · Camry tomorrow')
  assert.deepEqual(byType('request/context')[0].data, { provider: 'fake', model: 'm1' })
  assert.deepEqual(byType('request/header')[0].data.header.tools.map((tool) => tool.name), ['create'])
  assert.equal(byType('system/message')[0].data.message.content[0].text, SYSTEM.content)
  assert.deepEqual(byType('assistant/message')[0].data.usage, { inputTokens: 900, outputTokens: 20, totalTokens: 920 })
  assert.equal(store.attached.length, 1, 'the Session was not added to the workspace')
  assert.ok(store.snapshots >= 1, 'the projection cache was not refreshed')

  assert.equal((await post(port, ask(SECOND, { user: 'telegram:1' }))).status, 200)
  const second = await linkedRow(webRoutes)
  assert.equal(second.session, first.session, 'the continuation went to another Session')
  assert.equal(store.sessions.size, 1)
  assert.deepEqual(types(session).slice(12), [
    'turn/start', 'compaction/prune', 'tool/result', 'user/message', 'step/start',
    'assistant/message', 'tool/call', 'tool/result', 'step/end', 'turn/end',
  ])
  // What the host shows is the history the client sent, with the caller's reply where the call was answered.
  assert.deepEqual(surface(session), [
    ['system', SYSTEM.content], ['user', 'Camry tomorrow'], ['assistant', 'create'], ['tool', 'Which plate?'],
    ['user', 'A123BC777'], ['assistant', 'clarify'], ['tool', ''],
  ])
  assert.equal(byType('tool/result')[1].data.message.toolCallId, 'call_create')
  assert.equal(byType('system/message').length, 1, 'the system prompt was recorded twice')
  assert.equal(byType('user/message').length, 2)
  validate(store)
})

await check('another caller, or a history that is not a continuation, gets its own Session', async () => {
  const store = sessionStore()
  const { port, webRoutes } = mount({ recordSessions: true }, SCRIPT, store)
  await post(port, ask(FIRST, { user: 'telegram:1' }))
  const first = (await linkedRow(webRoutes)).session

  await post(port, ask(SECOND, { user: 'telegram:2' }))
  const other = (await linkedRow(webRoutes)).session
  assert.notEqual(other, first, 'two callers shared a Session')
  // The whole history the second caller sent is there, with results it already knew written directly.
  assert.deepEqual(surface(store.sessions.get(other)).slice(1, 5), [
    ['user', 'Camry tomorrow'], ['assistant', 'create'], ['tool', 'Which plate?'], ['user', 'A123BC777'],
  ])
  assert.ok(types(store.sessions.get(other)).every((type, at, all) => type !== 'tool/result' || all[at - 1] === 'tool/call'))

  const rewritten = [{ role: 'user', content: 'Camry today' }, ...SECOND.slice(1)]
  await post(port, ask(rewritten, { user: 'telegram:1' }))
  assert.equal(store.sessions.size, 3, 'a rewritten history was appended to the old Session')
  assert.equal(store.sessions.get(first).events.length, 12, 'the first Session was touched')
  validate(store)
})

await check('a restart continues the same Session', async () => {
  const store = sessionStore()
  const before = mount({ recordSessions: true }, SCRIPT, store)
  await post(before.port, ask(FIRST))
  const first = (await linkedRow(before.webRoutes)).session

  const after = mount({ recordSessions: true }, [SCRIPT[1]], store, before.home)
  await post(after.port, ask(SECOND))
  assert.equal((await linkedRow(after.webRoutes)).session, first)
  assert.equal(store.sessions.size, 1)
  validate(store)
})

/** What the host writes into a log when a Session is opened: its own settings, no conversation. */
const openedInHost = (store, id) => {
  const log = store.sessions.get(id).events
  for (const type of ['session/end-seed', 'permission/preset']) log.push({ seq: log.length, time: 0, type, data: {} })
}

await check('a Session open in the host is written through it, and stays one', async () => {
  const store = sessionStore()
  const { port, webRoutes } = mount({ recordSessions: true }, SCRIPT, store)
  await post(port, ask(FIRST))
  const first = (await linkedRow(webRoutes)).session
  openedInHost(store, first)
  store.owned.add(first)

  await post(port, ask(SECOND))
  assert.equal((await linkedRow(webRoutes)).session, first, 'the open Session was abandoned')
  assert.equal(store.flushed, 1, 'the host was not asked to make the append durable')
  assert.deepEqual(surface(store.sessions.get(first)).slice(3, 5), [['tool', 'Which plate?'], ['user', 'A123BC777']])

  // Closed again, the store holds the host's bookkeeping too, and the Session still continues.
  store.owned.delete(first)
  const THIRD = [...SECOND, resent('clarify', { plate: 'A123BC777' }), reply('call_clarify', 'Ordered.'), { role: 'user', content: 'thanks' }]
  await post(port, ask(THIRD))
  assert.equal((await linkedRow(webRoutes)).session, first)
  assert.equal(store.sessions.size, 1)
  // The stand-ins for the host's own events carry no real payload, so its readers are not asked here.
  validate(store, { byHost: false })
})

await check('a Session continued in the host, or one that cannot be opened, is replaced, never corrupted', async () => {
  for (const spoil of [
    // Someone typed into the recorded Session and ran an agent there.
    (store, id) => store.sessions.get(id).events.push({ seq: 12, time: 0, type: 'turn/start', data: { turn: 2 } }),
    (store, id) => { store.persistence.open = async () => { throw new Error('gone') } },
  ]) {
    const store = sessionStore()
    const { port, webRoutes } = mount({ recordSessions: true }, SCRIPT, store)
    await post(port, ask(FIRST))
    const first = (await linkedRow(webRoutes)).session
    spoil(store, first)
    const length = store.sessions.get(first).events.length

    await post(port, ask(SECOND))
    const second = (await linkedRow(webRoutes)).session
    assert.notEqual(second, first)
    assert.equal(store.sessions.get(first).events.length, length, 'the unavailable Session was written to')
    assert.equal(store.sessions.get(second).events.filter((event) => event.type === 'user/message').length, 2)
  }
})

await check('a session store that fails never fails the request', async () => {
  const store = sessionStore()
  store.failing = true
  const { port, webRoutes } = mount({ recordSessions: true }, SCRIPT, store)
  const response = await post(port, ask(FIRST))
  assert.equal(response.status, 200)
  assert.equal(JSON.parse(response.text).choices[0].message.tool_calls[0].function.name, 'create')
  await new Promise((resolve) => setTimeout(resolve, 50))
  assert.equal((await recentRows(webRoutes))[0].session, undefined)

  // A profile without the session services behaves the same way.
  const bare = mount({ recordSessions: true }, SCRIPT, undefined)
  assert.equal((await post(bare.port, ask(FIRST))).status, 200)
})

await check('a streamed answer is recorded like a blocking one', async () => {
  const store = sessionStore()
  const { port, webRoutes } = mount({ recordSessions: true }, [[{ type: 'text-delta', text: 'Hello' }, { type: 'text-delta', text: ' there' }]], store)
  const response = await post(port, { model: 'fake/m1', stream: true, messages: [{ role: 'user', content: 'hi' }] })
  assert.equal(response.status, 200)
  const session = store.sessions.get((await linkedRow(webRoutes)).session)
  const answer = session.events.find((event) => event.type === 'assistant/message')
  assert.deepEqual(answer.data.message.content, [{ type: 'text', text: 'Hello there' }])
  assert.equal(session.events.find((event) => event.type === 'system/message').data.message.content.length, 0)
  validate(store)
})

await check('a reported history fills in the latest reply at once, and the next request appends only what is new', async () => {
  const store = sessionStore()
  const { port, webRoutes } = mount({ recordSessions: true }, SCRIPT, store)
  const note = async (messages) => JSON.parse((await post(port, ask(messages), '/v1/sessions/history')).text)

  // Nothing recorded yet: a note never starts a Session.
  assert.deepEqual(await note(FIRST), { session: null })
  assert.equal(store.sessions.size, 0)

  await post(port, ask(FIRST))
  const first = (await linkedRow(webRoutes)).session
  const session = store.sessions.get(first)
  const replied = SECOND.slice(0, 3)
  assert.deepEqual(await note(replied), { session: first })
  assert.deepEqual(surface(session).slice(1), [['user', 'Camry tomorrow'], ['assistant', 'create'], ['tool', 'Which plate?']])
  assert.deepEqual(types(session).slice(12), ['turn/start', 'compaction/prune', 'tool/result', 'turn/end'])
  const length = session.events.length

  // Reported twice, or with nothing new: nothing is written.
  assert.deepEqual(await note(replied), { session: first })
  assert.equal(session.events.length, length)

  // A button press the client answered without a model is reported the same way.
  const pressed = [...replied, { role: 'user', content: '{"button": "List", "reply": "No passes."}' }]
  assert.deepEqual(await note(pressed), { session: first })
  assert.deepEqual(types(session).slice(length), ['turn/start', 'user/message', 'turn/end'])

  // The next request carries all of it again; only its own message and answer are new.
  await post(port, ask([...pressed, { role: 'user', content: 'A123BC777' }]))
  assert.equal((await linkedRow(webRoutes)).session, first)
  assert.equal(store.sessions.size, 1)
  assert.deepEqual(surface(session).slice(3), [
    ['tool', 'Which plate?'], ['user', '{"button": "List", "reply": "No passes."}'], ['user', 'A123BC777'], ['assistant', 'clarify'], ['tool', ''],
  ])
  assert.equal((await recentRows(webRoutes)).length, 2, 'a note became a call-log row')
  validate(store)

  // With recording off the route answers, and stores nothing.
  const off = mount({}, SCRIPT, store)
  assert.deepEqual(JSON.parse((await post(off.port, ask(FIRST), '/v1/sessions/history')).text), { session: null })
})

await check('a request that says "store": false is answered and logged, never stored', async () => {
  const store = sessionStore()
  const { port, webRoutes } = mount({ recordSessions: true }, SCRIPT, store)
  const unkept = { store: false }

  const answered = await post(port, ask(FIRST, unkept))
  assert.equal(answered.status, 200)
  assert.equal(JSON.parse(answered.text).choices[0].message.tool_calls[0].function.name, 'create')
  const rows = await recentRows(webRoutes)
  assert.equal(rows.length, 1, 'the request is missing from the call log')
  assert.equal(rows[0].session, undefined, 'the call-log row links a Session')
  assert.equal(store.sessions.size, 0, 'an opted-out conversation was stored')

  // Its history, reported the same way, is not stored either — and starts nothing.
  const reported = JSON.parse((await post(port, ask(SECOND.slice(0, 3), unkept), '/v1/sessions/history')).text)
  assert.deepEqual(reported, { session: null })
  assert.equal(store.sessions.size, 0)

  // The opt-out is per request: the same conversation without it is recorded as usual,
  // and a later opted-out request neither adds to that Session nor splits it.
  await post(port, ask(FIRST))
  const kept = (await linkedRow(webRoutes)).session
  const length = store.sessions.get(kept).events.length
  await post(port, ask(SECOND, unkept))
  assert.equal(store.sessions.size, 1)
  assert.equal(store.sessions.get(kept).events.length, length)
  // Only `false` opts out: `true`, like leaving the field out, is recorded.
  await post(port, ask([{ role: 'user', content: 'Another one' }], { store: true }))
  assert.equal(store.sessions.size, 2)
  validate(store)
})

for (const [ok, name] of results) console.log(`${ok ? 'ok  ' : 'FAIL'}  ${name}`)
const failed = results.filter(([ok]) => !ok)
console.log(`\n${results.length - failed.length}/${results.length} checks passed${host === undefined ? '' : ' (logs validated by the host)'}`)
process.exit(failed.length === 0 ? 0 : 1)
