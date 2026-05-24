"use strict";

var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __hasOwnProp = Object.prototype.hasOwnProperty;

var __export = (target, all) => {
  for (var name in all)
    __defProp(target, name, { get: all[name], enumerable: true });
};

var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (var key of __getOwnPropNames(from)) {
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, {
          get: () => from[key],
          enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable,
        });
    }
  }
  return to;
};

var __toCommonJS = (mod) =>
  __copyProps(__defProp({}, "__esModule", { value: true }), mod);

// Module exports
var plugin_exports = {};
__export(plugin_exports, { default: () => QuillPilotPlugin });
module.exports = __toCommonJS(plugin_exports);

// Dependencies
var obsidian = require("obsidian");
var state = require("@codemirror/state");
var view = require("@codemirror/view");

// ─── API Client ──────────────────────────────────────────────────────────────

var QuillPilotClient = class {
  constructor(baseUrl) {
    this.baseUrl = baseUrl;
  }

  setBaseUrl(url) {
    this.baseUrl = url;
  }

  async health() {
    var res = await obsidian.requestUrl({
      url: `${this.baseUrl}/health`,
      method: "GET",
      throw: false,
    });
    if (res.status !== 200)
      throw new Error(`health ${res.status}: ${res.text}`);
    return res.json;
  }

  async suggest(req, signal) {
    var res = await obsidian.requestUrl({
      url: `${this.baseUrl}/suggest`,
      method: "POST",
      contentType: "application/json",
      body: JSON.stringify(req),
      throw: false,
    });
    if (signal?.aborted)
      throw new DOMException("aborted", "AbortError");
    if (res.status !== 200)
      throw new Error(`suggest ${res.status}: ${res.text}`);
    return res.json;
  }
};

// ─── Settings ────────────────────────────────────────────────────────────────

var DEFAULT_SETTINGS = {
  serverUrl: "http://127.0.0.1:8765",
  maxNewTokens: 30,
  temperature: 0.8,
  topK: 40,
  triggerDelayMs: 500,
  contextChars: 3000,
  enabled: true,
};

var QuillPilotSettingsTab = class extends obsidian.PluginSettingTab {
  constructor(app, plugin) {
    super(app, plugin);
    this.plugin = plugin;
  }

  display() {
    var { containerEl } = this;
    containerEl.empty();
    containerEl.createEl("h2", { text: "Quill Pilot" });

    new obsidian.Setting(containerEl)
      .setName("Enable suggestions")
      .setDesc("Master switch. When off, no requests are made.")
      .addToggle((toggle) =>
        toggle.setValue(this.plugin.settings.enabled).onChange(async (val) => {
          this.plugin.settings.enabled = val;
          await this.plugin.saveSettings();
        })
      );

    new obsidian.Setting(containerEl)
      .setName("Server URL")
      .setDesc("Your local Quill Pilot FastAPI server. Default: http://127.0.0.1:8765")
      .addText((text) =>
        text
          .setPlaceholder("http://127.0.0.1:8765")
          .setValue(this.plugin.settings.serverUrl)
          .onChange(async (val) => {
            this.plugin.settings.serverUrl = val.trim().replace(/\/$/, "");
            await this.plugin.saveSettings();
          })
      );

    new obsidian.Setting(containerEl)
      .setName("Max new tokens")
      .setDesc("How many tokens to generate per suggestion (1-256).")
      .addSlider((slider) =>
        slider
          .setLimits(5, 120, 1)
          .setValue(this.plugin.settings.maxNewTokens)
          .setDynamicTooltip()
          .onChange(async (val) => {
            this.plugin.settings.maxNewTokens = val;
            await this.plugin.saveSettings();
          })
      );

    new obsidian.Setting(containerEl)
      .setName("Temperature")
      .setDesc("Sampling temperature \u2014 lower = safer, higher = more creative.")
      .addSlider((slider) =>
        slider
          .setLimits(0.1, 1.5, 0.05)
          .setValue(this.plugin.settings.temperature)
          .setDynamicTooltip()
          .onChange(async (val) => {
            this.plugin.settings.temperature = val;
            await this.plugin.saveSettings();
          })
      );

    new obsidian.Setting(containerEl)
      .setName("Top-k")
      .setDesc("Only sample from the top-k most likely tokens.")
      .addSlider((slider) =>
        slider
          .setLimits(5, 200, 5)
          .setValue(this.plugin.settings.topK)
          .setDynamicTooltip()
          .onChange(async (val) => {
            this.plugin.settings.topK = val;
            await this.plugin.saveSettings();
          })
      );

    new obsidian.Setting(containerEl)
      .setName("Trigger delay (ms)")
      .setDesc("How long to wait after you stop typing before asking for a suggestion.")
      .addSlider((slider) =>
        slider
          .setLimits(150, 2000, 50)
          .setValue(this.plugin.settings.triggerDelayMs)
          .setDynamicTooltip()
          .onChange(async (val) => {
            this.plugin.settings.triggerDelayMs = val;
            await this.plugin.saveSettings();
          })
      );

    new obsidian.Setting(containerEl)
      .setName("Context characters")
      .setDesc(
        "How many characters of preceding text to send as context. The server will tokenize and truncate to the model's max context window."
      )
      .addSlider((slider) =>
        slider
          .setLimits(500, 8000, 100)
          .setValue(this.plugin.settings.contextChars)
          .setDynamicTooltip()
          .onChange(async (val) => {
            this.plugin.settings.contextChars = val;
            await this.plugin.saveSettings();
          })
      );

    containerEl.createEl("h3", { text: "Keybindings" });
    var ul = containerEl.createEl("ul");
    ul.createEl("li", { text: "Tab \u2014 accept the currently shown suggestion" });
    ul.createEl("li", { text: "Esc \u2014 dismiss the suggestion" });
    ul.createEl("li", {
      text: "Ctrl/Cmd+Shift+Space \u2014 force a suggestion right now (bypasses trigger delay)",
    });
  }
};

// ─── Ghost Suggestion (CodeMirror Extension) ─────────────────────────────────

var setGhostEffect = state.StateEffect.define();

var GhostWidget = class extends view.WidgetType {
  constructor(text) {
    super();
    this.text = text;
  }

  eq(other) {
    return other.text === this.text;
  }

  toDOM() {
    var span = document.createElement("span");
    span.className = "quill-pilot-ghost";
    span.textContent = this.text;
    return span;
  }

  ignoreEvent() {
    return true;
  }
};

var ghostField = state.StateField.define({
  create() {
    return view.Decoration.none;
  },
  update(deco, tr) {
    if (tr.docChanged) deco = view.Decoration.none;

    for (var e of tr.effects) {
      if (e.is(setGhostEffect)) {
        var s = e.value;
        if (s === null || s.text.length === 0) {
          deco = view.Decoration.none;
        } else {
          var widget = view.Decoration.widget({
            widget: new GhostWidget(s.text),
            side: 1,
          });
          deco = view.Decoration.set([widget.range(s.from)]);
        }
      }
    }
    return deco;
  },
  provide: (f) => view.EditorView.decorations.from(f),
});

function ghostIsActive(editorState) {
  var set = editorState.field(ghostField, false);
  if (!set) return false;
  var any = false;
  set.between(0, editorState.doc.length, () => {
    any = true;
    return false;
  });
  return any;
}

function currentGhost(editorState) {
  var set = editorState.field(ghostField, false);
  if (!set) return null;
  var found = null;
  set.between(0, editorState.doc.length, (from, _to, deco) => {
    var w = deco.spec.widget;
    if (w) found = { from, text: w.text };
    return false;
  });
  return found;
}

// ─── Main Plugin ─────────────────────────────────────────────────────────────

var QuillPilotPlugin = class extends obsidian.Plugin {
  constructor() {
    super(...arguments);
    this.statusEl = null;
    this.inflight = null;
    this.triggerSuggestion = null;
  }

  async onload() {
    await this.loadSettings();
    this.client = new QuillPilotClient(this.settings.serverUrl);

    this.statusEl = this.addStatusBarItem();
    this.setStatus("idle");

    this.addSettingTab(new QuillPilotSettingsTab(this.app, this));

    this.registerEditorExtension([
      ghostField,
      state.Prec.highest(
        view.keymap.of([
          {
            key: "Tab",
            run: (v) => this.acceptGhost(v),
          },
          {
            key: "Escape",
            run: (v) => this.dismissGhost(v),
          },
        ])
      ),
      view.EditorView.updateListener.of((update) => {
        if (!this.settings.enabled) return;
        if (!update.docChanged) return;
        this.abortInflight();
        this.setStatus("idle");
        this.scheduleSuggest(update.view);
      }),
    ]);

    this.rebuildTrigger();

    this.addCommand({
      id: "quill-pilot-force-suggest",
      name: "Force a suggestion now",
      hotkeys: [{ modifiers: ["Mod", "Shift"], key: " " }],
      editorCallback: (editor, ctx) => {
        var cm = editor.cm;
        if (cm) this.requestSuggest(cm, true);
      },
    });

    this.addCommand({
      id: "quill-pilot-toggle",
      name: "Toggle suggestions on/off",
      callback: async () => {
        this.settings.enabled = !this.settings.enabled;
        await this.saveSettings();
        new obsidian.Notice(
          `Quill Pilot ${this.settings.enabled ? "enabled" : "disabled"}`
        );
      },
    });

    this.addCommand({
      id: "quill-pilot-check-server",
      name: "Check server connection",
      callback: async () => {
        try {
          var h = await this.client.health();
          new obsidian.Notice(
            `Quill Pilot OK \u2014 ${(h.params / 1e6).toFixed(1)}M params, ${h.trained_steps.toLocaleString()} steps, ${h.device}`
          );
        } catch (err) {
          new obsidian.Notice(`Quill Pilot server unreachable: ${err.message}`);
        }
      },
    });
  }

  onunload() {
    this.abortInflight();
  }

  async loadSettings() {
    this.settings = Object.assign({}, DEFAULT_SETTINGS, await this.loadData());
  }

  async saveSettings() {
    await this.saveData(this.settings);
    this.client.setBaseUrl(this.settings.serverUrl);
    this.rebuildTrigger();
  }

  rebuildTrigger() {
    this.triggerSuggestion = obsidian.debounce(
      (editorView) => this.requestSuggest(editorView, false),
      this.settings.triggerDelayMs,
      true
    );
  }

  scheduleSuggest(editorView) {
    if (this.triggerSuggestion) this.triggerSuggestion(editorView);
  }

  async requestSuggest(editorView, force) {
    if (!this.settings.enabled && !force) return;

    var editorState = editorView.state;
    var cursor = editorState.selection.main.head;
    var lineEnd = editorState.doc.lineAt(cursor).to;

    if (cursor !== lineEnd && !force) return;

    var start = Math.max(0, cursor - this.settings.contextChars);
    var prefix = editorState.doc.sliceString(start, cursor);

    if (prefix.trim().length < 3 && !force) return;

    this.abortInflight();
    this.inflight = new AbortController();
    this.setStatus("loading");

    try {
      var res = await this.client.suggest(
        {
          prefix,
          max_new_tokens: this.settings.maxNewTokens,
          temperature: this.settings.temperature,
          top_k: this.settings.topK,
          stop_at_eot: true,
        },
        this.inflight.signal
      );

      if (editorView.state.selection.main.head !== cursor) {
        this.setStatus("idle");
        return;
      }

      if (res.suggestion.length === 0) {
        this.setStatus("idle");
        return;
      }

      editorView.dispatch({
        effects: setGhostEffect.of({ from: cursor, text: res.suggestion }),
      });
      this.setStatus(`${res.tokens_generated} tok \u00B7 ${res.ms.toFixed(0)}ms`);
    } catch (err) {
      if (err.name === "AbortError") return;
      console.error("[quill-pilot]", err);
      this.setStatus("error", true);
    } finally {
      this.inflight = null;
    }
  }

  abortInflight() {
    if (this.inflight) {
      this.inflight.abort();
      this.inflight = null;
    }
  }

  acceptGhost(editorView) {
    if (!ghostIsActive(editorView.state)) return false;
    var ghost = currentGhost(editorView.state);
    if (!ghost) return false;

    editorView.dispatch({
      changes: { from: ghost.from, to: ghost.from, insert: ghost.text },
      selection: { anchor: ghost.from + ghost.text.length },
      effects: setGhostEffect.of(null),
    });
    this.setStatus("idle");
    return true;
  }

  dismissGhost(editorView) {
    if (!ghostIsActive(editorView.state)) return false;
    editorView.dispatch({ effects: setGhostEffect.of(null) });
    this.setStatus("idle");
    return true;
  }

  setStatus(text, isError) {
    if (!this.statusEl) return;
    this.statusEl.setText(`\u2712 ${text}`);
    this.statusEl.classList.toggle("quill-pilot-status", true);
    this.statusEl.classList.toggle("is-loading", text === "loading");
    this.statusEl.classList.toggle("is-error", !!isError);
  }
};
