/**
 * dsh-openai-gateway — conversation recording.
 *
 * The gateway is stateless: a client resends its whole history with every
 * request, and nothing on the host remembers what a model was actually given.
 * This module stores each served conversation as an ordinary DSH Session, so
 * the host's own viewers — the chat, a context inspector — can open it.
 *
 * One conversation is one Session. A request continues a recorded Session when
 * its history begins with exactly what that Session already holds: the same
 * `user`, system prompt and tools, and every earlier message. Anything else —
 * a new chat, a history the client trimmed or rewrote, a changed prompt —
 * starts a new Session, so a Session always shows a context that really grew
 * the way it is drawn.
 *
 * How a request is laid out in the log: one request is one turn of one step,
 * holding what the request added to the history and then the model's answer.
 * The host's format closes a step only when each of its tool calls has a
 * result, and treats a turn left open as a crash to repair the moment someone
 * looks. But what the client did with the answer's tool calls is not known
 * when the answer is stored. So an answer is written with an empty result per
 * call, which closes the turn at once, and the real result is put in that
 * place when the client tells — the surface the host shows is then exactly
 * the history the client sent.
 *
 * The client tells either way: its next request carries the result in its
 * history, or it reports the history at once with `note`, without asking a
 * model. What a note adds is a turn of its own, with no step.
 *
 * Only `node:` builtins are imported. The host services are looked up when a
 * request is recorded, never at mount, so the gateway loads in any profile.
 */
import { createHash, randomUUID } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

/** The stored Session format this module writes. A host on another one refuses the create. */
const SESSION_FORMAT_VERSION = 4
const INDEX_FILENAME = 'sessions.json'
/** Conversations remembered for continuation; older ones start a new Session when they resume. */
const INDEX_LIMIT = 500
/** The host's own limit for a Session title, in UTF-8 bytes. */
const TITLE_MAX_BYTES = 80

/**
 * Create the recorder.
 *
 * @param ctx - the plugin context; `sessionPersistence` and `workspaceRegistry`
 *   are required at record time, `sessionProjectionCache` is used when mounted.
 * @param options.dir - plugin-owned directory holding the continuation index.
 * @param options.workspaceDir - directory the recorded Sessions are grouped
 *   under as one workspace; created when missing.
 * @param options.warn - receives one line when a conversation cannot be stored.
 * @returns two operations, each resolving to the id of the Session now holding
 *   what it was given, or `undefined` when nothing was stored. Neither rejects,
 *   and they write one at a time, in call order.
 *
 *   `record(exchange)` stores one answered request, starting a Session when the
 *   request continues none.
 *
 *   `note(history)` stores what a client says happened since: the same fields
 *   without `answeredAt` and `answer`. It only continues a recorded
 *   conversation; a history that extends none is not stored.
 *
 * An exchange is one answered request, in the host's own message shapes:
 *   at, answeredAt — when it arrived and when the answer was complete (ms);
 *   user           — the caller's conversation label, if it sent one;
 *   config         — the call config that was served (`provider`, `model`, …);
 *   system, tools  — the system prompt and tool schemas, as sent to the model;
 *   messages       — the history, as sent to the model;
 *   answer         — `{ text, reasoning, tools: Map(index → { id, name, arguments }), usage }`.
 */
export function createSessionRecorder(ctx, { dir, workspaceDir, warn }) {
  const index = loadIndex(dir)
  let queue = Promise.resolve()
  let lastWarning
  const queued = (store) => {
    queue = queue.then(async () => {
      try {
        const session = await store()
        saveIndex(dir, index)
        lastWarning = undefined
        return session
      } catch (error) {
        const message = `conversation not recorded: ${error?.message ?? error}`
        // A profile without a session store fails the same way on every request.
        if (message !== lastWarning) warn(message)
        lastWarning = message
        return undefined
      }
    })
    return queue
  }
  return {
    record: (exchange) => queued(() => store(ctx, index, workspaceDir, exchange, replyMessage(exchange))),
    note: (history) => queued(() => store(ctx, index, workspaceDir, history, undefined)),
  }
}

/**
 * Store what `exchange` adds to the conversation it continues. `reply` is the
 * model's answer as a history message; without one this is a note, which may
 * only continue a recorded conversation.
 */
async function store(ctx, index, workspaceDir, exchange, reply) {
  const persistence = ctx.get('sessionPersistence')
  const workspaces = ctx.get('workspaceRegistry')
  if (persistence === undefined || workspaces === undefined) {
    throw new Error('this profile has no session store')
  }

  const user = exchange.user ?? null
  const head = digest([exchange.system ?? '', exchange.tools.map((tool) => [tool.name, tool.description, canonical(tool.parameters)])])
  const prints = exchange.messages.map(print)

  let entry = continuedBy(index, user, head, prints)
  let target = entry === undefined ? undefined : await reopen(ctx, persistence, entry)
  if (target === undefined) entry = undefined
  if (reply === undefined) {
    if (entry === undefined) return undefined
    if (entry.prints.length === prints.length) return entry.session
  }

  const log = new Log(entry === undefined ? undefined : { ...entry.cursor, next: target.next }, exchange.at)
  if (entry === undefined) log.begin(exchange)
  log.history(exchange.messages.slice(entry?.prints.length ?? 0))
  if (reply === undefined) log.close()
  else log.answer(exchange, reply)

  let workspace
  if (target === undefined) {
    workspace = await workspaceAt(workspaces, workspaceDir)
    const header = {
      version: SESSION_FORMAT_VERSION,
      id: randomUUID(),
      createdAt: exchange.at,
      cwd: workspace.path,
      isSeeded: false,
    }
    target = stored(ctx, await persistence.create(header), 0)
  }
  await target.write(log.events)
  await workspace?.attachSession(target.id)

  if (entry !== undefined) index.splice(index.indexOf(entry), 1)
  const recorded = reply === undefined ? prints : [...prints, print(reply)]
  index.unshift({ session: target.id, user, head, prints: recorded, cursor: log.cursor(), at: exchange.at })
  index.length = Math.min(index.length, INDEX_LIMIT)
  return target.id
}

/** The recorded conversation this history extends or equals: the longest one it begins with. */
function continuedBy(index, user, head, prints) {
  let best
  for (const entry of index) {
    if (entry.user !== user || entry.head !== head || entry.prints.length > prints.length) continue
    if (best !== undefined && best.prints.length >= entry.prints.length) continue
    if (entry.prints.every((value, position) => value === prints[position])) best = entry
  }
  return best
}

/**
 * Where a recorded Session can be appended to: `{ id, next, write(events) }`,
 * `next` being the seq its log now ends at. `undefined` when it cannot simply
 * be continued: it is gone, or someone continued the conversation in the host.
 * A Session someone has open in the host is live there and owns its log, so it
 * is written through the host, which also updates the open view; any other is
 * written straight to the store.
 */
async function reopen(ctx, persistence, entry) {
  const recorded = entry.cursor.next
  const sessions = ctx.get('sessions')
  const live = sessions?.get(entry.session)
  if (live !== undefined) {
    const since = Array.from({ length: Math.max(0, live.seq - recorded) }, (_, offset) => live.eventAt(recorded + offset))
    if (live.seq < recorded || !since.every(isBookkeeping)) return undefined
    return {
      id: entry.session,
      next: live.seq,
      async write(events) {
        // The host numbers the events itself, and gives the same seqs: they were numbered from its log's end.
        live.append(events.map(({ type, data, surfaceOp, sourceEventSeqs }) =>
          surfaceOp === undefined ? [type, data] : [type, data, { surfaceOp, ...(sourceEventSeqs === undefined ? {} : { sourceEventSeqs }) }]))
        await sessions.flush(live)
      },
    }
  }
  let handle
  try {
    handle = await persistence.open(entry.session, 'write')
    const { events } = await handle.read()
    if (events.length >= recorded && events.slice(recorded).every(isBookkeeping)) return stored(ctx, handle, events.length)
  } catch {
    /* fall through: the conversation goes on in a new Session */
  }
  await handle?.close()
  return undefined
}

/**
 * Whether an event written after a recorded exchange leaves its conversation
 * as recorded. Opening a Session makes the host note its own settings in the
 * log; a turn or a message means the conversation was continued there.
 */
function isBookkeeping(event) {
  return event !== undefined && event.surfaceOp === undefined && event.type !== 'turn/start'
}

/** A Session nobody has open, written through its own store handle, which is closed afterwards. */
function stored(ctx, handle, next) {
  return {
    id: handle.id,
    next,
    async write(events) {
      try {
        await handle.append(events)
        await handle.flush()
        // The host lists and summarizes a Session from this cache; refresh it from the stored log.
        const log = await handle.read()
        ctx.get('sessionProjectionCache')?.coldSnapshot(handle.header, handle.inheritedEventCount, log.events)
      } finally {
        await handle.close()
      }
    },
  }
}

async function workspaceAt(workspaces, directory) {
  mkdirSync(directory, { recursive: true })
  // `create` canonicalizes the path, and answers with the existing workspace when one is already there.
  return await workspaces.create(directory)
}

/** Builds the events of one exchange, continuing from where a Session's log stands. */
class Log {
  constructor(cursor, time) {
    this.events = []
    this.time = time
    // `pending`: the empty results standing in for what the client did with the last answer's tool calls,
    // in call order — each the seq and data of its event, since a replacement may change the content only.
    Object.assign(this, { next: 0, turn: 0, pending: [], route: '' }, cursor)
    this.pending = [...this.pending]
    this.inTurn = false
    this.inStep = false
  }

  cursor() {
    const { next, turn, pending, route } = this
    return { next, turn, pending, route }
  }

  add(event) {
    this.events.push({ ...event, seq: this.next, time: this.time })
    return this.next++
  }

  /** The head of a new Session: its title, the route and tools, and the system prompt. */
  begin(exchange) {
    this.openStep()
    this.add({ type: 'session/title', data: { title: titleOf(exchange), messageSeqs: [], source: { kind: 'user' } } })
    this.routeChanged(exchange, 'initial')
    const content = exchange.system ? [{ type: 'text', text: exchange.system }] : []
    this.add({
      type: 'system/message',
      surfaceOp: 'append',
      data: { turn: this.turn, step: 1, message: { id: randomUUID(), role: 'system', content, source: { kind: 'system-prompt' } } },
    })
  }

  /** The history messages a client added, in order. */
  history(messages) {
    for (let position = 0; position < messages.length; position += 1) {
      const message = messages[position]
      if (message.role === 'user') {
        this.openTurn()
        this.add({
          type: 'user/message',
          surfaceOp: 'append',
          data: { id: randomUUID(), role: 'user', content: message.content, source: { kind: 'user' } },
        })
      } else if (message.role === 'assistant') {
        // An answer the client already resolved: its results follow it in the same history.
        let end = position + 1
        while (messages[end]?.role === 'tool') end += 1
        this.assistant(message, undefined, messages.slice(position + 1, end))
        position = end - 1
      } else {
        this.resolve(message)
      }
    }
  }

  /** The answer the model just gave, which ends this exchange. */
  answer(exchange, reply) {
    this.openStep()
    if (routeOf(exchange) !== this.route) this.routeChanged(exchange, 'change')
    this.time = exchange.answeredAt
    this.assistant(reply, exchange.answer.usage, [])
  }

  /**
   * A model answer with its tool calls, which closes the turn. `results` are the
   * tool messages already known to answer the calls, in call order; a call
   * without one gets an empty result that `resolve` fills in later.
   */
  assistant(message, usage, results) {
    this.openStep()
    const at = { turn: this.turn, step: 1 }
    this.add({
      type: 'assistant/message',
      surfaceOp: 'append',
      data: { ...at, message, stream: [], ...(usage === undefined ? {} : { usage }) },
    })
    const calls = message.content.filter((block) => block.type === 'tool-call')
    const started = calls.map((block) =>
      this.add({ type: 'tool/call', data: { ...at, callId: block.id, name: block.name, arguments: block.arguments } }),
    )
    this.pending = []
    for (const [position, block] of calls.entries()) {
      const content = results[position]?.content ?? [{ type: 'text', text: '' }]
      // Under the recorded call's id: a client may have renamed it, and this id is the one that pairs.
      const result = { id: randomUUID(), role: 'tool', content, isError: false, source: { kind: 'tool', callId: block.id }, toolCallId: block.id }
      const data = { ...at, message: result }
      const seq = this.add({ type: 'tool/result', surfaceOp: 'append', sourceEventSeqs: [started[position]], data })
      if (results[position] === undefined) this.pending.push({ seq, data })
    }
    this.close()
  }

  /**
   * What the client did with a tool call of the last answer: it takes the place
   * of that call's empty result. Results answer calls in order. One that answers
   * no recorded call has no place in the log and is left out.
   */
  resolve(message) {
    const empty = this.pending.shift()
    if (empty === undefined) return
    this.openTurn()
    // The host meters a replacement by the event right before it, which states the price of what is
    // replaced; without one its token count ignores the new content. An empty result carries none.
    this.add({
      type: 'compaction/prune',
      data: { shadowedRange: { start: empty.seq, end: empty.seq }, shadowedSeqs: [empty.seq], shadowedTokenCount: 0 },
    })
    this.add({
      type: 'tool/result',
      surfaceOp: { op: 'replace', startSeq: empty.seq, endSeq: empty.seq },
      sourceEventSeqs: [empty.seq],
      data: { ...empty.data, message: { ...empty.data.message, content: message.content } },
    })
  }

  routeChanged(exchange, reason) {
    const { provider, model } = exchange.config
    this.route = routeOf(exchange)
    this.add({ type: 'request/context', data: { provider, model } })
    // The host's header carries tools only when there are some.
    const tools = exchange.tools.length === 0 ? {} : { tools: exchange.tools }
    this.add({ type: 'request/header', data: { reason, header: { config: exchange.config, ...tools } } })
  }

  /** A turn holds what one request or one note added. The host accepts messages in a turn outside any step. */
  openTurn() {
    if (this.inTurn) return
    this.inTurn = true
    this.turn += 1
    this.add({ type: 'turn/start', data: { turn: this.turn } })
  }

  /** The step of a turn holds the model's part: its answer, and before a first answer the system prompt. */
  openStep() {
    this.openTurn()
    if (this.inStep) return
    this.inStep = true
    this.add({ type: 'step/start', data: { turn: this.turn, step: 1 } })
  }

  /** End the turn in hand, if any: a log never ends inside one. */
  close() {
    if (!this.inTurn) return
    if (this.inStep) this.add({ type: 'step/end', data: { turn: this.turn, step: 1 } })
    this.add({ type: 'turn/end', data: { turn: this.turn, reason: { kind: 'completed' } } })
    this.inTurn = false
    this.inStep = false
  }
}

function routeOf(exchange) {
  return `${exchange.config.provider}/${exchange.config.model}`
}

/** The model's answer as a history message, in the shape the next request will resend it. */
function replyMessage(exchange) {
  const { answer, config } = exchange
  const content = []
  if (answer.reasoning.length > 0) content.push({ type: 'reasoning', text: answer.reasoning })
  if (answer.text.length > 0) content.push({ type: 'text', text: answer.text })
  for (const [, tool] of [...answer.tools.entries()].sort((a, b) => a[0] - b[0])) {
    content.push({
      type: 'tool-call',
      id: tool.id.length > 0 ? tool.id : `call_${randomUUID()}`,
      name: tool.name.length > 0 ? tool.name : 'unknown',
      arguments: tool.arguments.length > 0 ? tool.arguments : '{}',
    })
  }
  if (content.length === 0) content.push({ type: 'text', text: '' })
  return { id: randomUUID(), role: 'assistant', content, source: { kind: 'model', provider: config.provider, model: config.model } }
}

function titleOf(exchange) {
  const first = exchange.messages.find((message) => message.role === 'user')
  const said = (first?.content ?? []).find((block) => block.type === 'text' && block.text.trim().length > 0)?.text ?? ''
  const title = `${exchange.user ?? routeOf(exchange)} · ${said}`.replace(/\s+/g, ' ').trim()
  let cut = title
  while (Buffer.byteLength(cut) > TITLE_MAX_BYTES) cut = cut.slice(0, -1)
  return cut
}

/**
 * What makes two messages the same message across requests. Ids are left out —
 * the gateway and its clients each mint their own — and so is reasoning, which
 * clients do not send back.
 */
function print(message) {
  const blocks = []
  for (const block of message.content) {
    if (block.type === 'text' && block.text.length > 0) blocks.push(['text', block.text])
    else if (block.type === 'tool-call') blocks.push(['call', block.name, canonical(block.arguments)])
    else if (block.type === 'image') blocks.push(['image', block.attachment.mediaType, block.attachment.bytes, block.attachment.width, block.attachment.height])
    else if (block.type === 'file') blocks.push(['file', block.attachment.name, block.attachment.bytes])
  }
  return digest([message.role, blocks])
}

/** JSON with sorted keys, so re-serialized tool arguments and schemas compare equal. */
function canonical(value) {
  let parsed = value
  if (typeof value === 'string') {
    try {
      parsed = JSON.parse(value)
    } catch {
      return value
    }
  }
  return JSON.stringify(parsed, (_key, inner) =>
    inner !== null && typeof inner === 'object' && !Array.isArray(inner)
      ? Object.fromEntries(Object.entries(inner).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)))
      : inner,
  )
}

function digest(value) {
  return createHash('sha256').update(JSON.stringify(value)).digest('hex').slice(0, 24)
}

function loadIndex(dir) {
  try {
    const parsed = JSON.parse(readFileSync(join(dir, INDEX_FILENAME), 'utf8'))
    return Array.isArray(parsed.conversations) ? parsed.conversations : []
  } catch {
    // No index yet, or an unreadable one: every conversation starts a new Session.
    return []
  }
}

function saveIndex(dir, index) {
  mkdirSync(dir, { recursive: true })
  const path = join(dir, INDEX_FILENAME)
  writeFileSync(`${path}.tmp`, `${JSON.stringify({ version: 1, conversations: index })}\n`, { mode: 0o600 })
  renameSync(`${path}.tmp`, path)
}
