import { App, PluginSettingTab, Setting } from "obsidian";
import type QuillPilotPlugin from "./main";

export interface QuillPilotSettings {
  serverUrl: string;
  maxNewTokens: number;
  temperature: number;
  topK: number;
  triggerDelayMs: number;
  contextChars: number;
  enabled: boolean;
}

export const DEFAULT_SETTINGS: QuillPilotSettings = {
  serverUrl: "http://127.0.0.1:8765",
  maxNewTokens: 30,
  temperature: 0.8,
  topK: 40,
  triggerDelayMs: 500,
  contextChars: 3000,
  enabled: true,
};

export class QuillPilotSettingsTab extends PluginSettingTab {
  plugin: QuillPilotPlugin;

  constructor(app: App, plugin: QuillPilotPlugin) {
    super(app, plugin);
    this.plugin = plugin;
  }

  display(): void {
    const { containerEl } = this;
    containerEl.empty();
    containerEl.createEl("h2", { text: "Quill Pilot" });

    new Setting(containerEl)
      .setName("Enable suggestions")
      .setDesc("Master switch. When off, no requests are made.")
      .addToggle((t) =>
        t.setValue(this.plugin.settings.enabled).onChange(async (v) => {
          this.plugin.settings.enabled = v;
          await this.plugin.saveSettings();
        }),
      );

    new Setting(containerEl)
      .setName("Server URL")
      .setDesc("Your local Quill Pilot FastAPI server. Default: http://127.0.0.1:8765")
      .addText((t) =>
        t
          .setPlaceholder("http://127.0.0.1:8765")
          .setValue(this.plugin.settings.serverUrl)
          .onChange(async (v) => {
            this.plugin.settings.serverUrl = v.trim().replace(/\/$/, "");
            await this.plugin.saveSettings();
          }),
      );

    new Setting(containerEl)
      .setName("Max new tokens")
      .setDesc("How many tokens to generate per suggestion (1-256).")
      .addSlider((s) =>
        s
          .setLimits(5, 120, 1)
          .setValue(this.plugin.settings.maxNewTokens)
          .setDynamicTooltip()
          .onChange(async (v) => {
            this.plugin.settings.maxNewTokens = v;
            await this.plugin.saveSettings();
          }),
      );

    new Setting(containerEl)
      .setName("Temperature")
      .setDesc("Sampling temperature — lower = safer, higher = more creative.")
      .addSlider((s) =>
        s
          .setLimits(0.1, 1.5, 0.05)
          .setValue(this.plugin.settings.temperature)
          .setDynamicTooltip()
          .onChange(async (v) => {
            this.plugin.settings.temperature = v;
            await this.plugin.saveSettings();
          }),
      );

    new Setting(containerEl)
      .setName("Top-k")
      .setDesc("Only sample from the top-k most likely tokens.")
      .addSlider((s) =>
        s
          .setLimits(5, 200, 5)
          .setValue(this.plugin.settings.topK)
          .setDynamicTooltip()
          .onChange(async (v) => {
            this.plugin.settings.topK = v;
            await this.plugin.saveSettings();
          }),
      );

    new Setting(containerEl)
      .setName("Trigger delay (ms)")
      .setDesc("How long to wait after you stop typing before asking for a suggestion.")
      .addSlider((s) =>
        s
          .setLimits(150, 2000, 50)
          .setValue(this.plugin.settings.triggerDelayMs)
          .setDynamicTooltip()
          .onChange(async (v) => {
            this.plugin.settings.triggerDelayMs = v;
            await this.plugin.saveSettings();
          }),
      );

    new Setting(containerEl)
      .setName("Context characters")
      .setDesc(
        "How many characters of preceding text to send as context. The server will tokenize and truncate to the model's max context window.",
      )
      .addSlider((s) =>
        s
          .setLimits(500, 8000, 100)
          .setValue(this.plugin.settings.contextChars)
          .setDynamicTooltip()
          .onChange(async (v) => {
            this.plugin.settings.contextChars = v;
            await this.plugin.saveSettings();
          }),
      );

    containerEl.createEl("h3", { text: "Keybindings" });
    const ul = containerEl.createEl("ul");
    ul.createEl("li", { text: "Tab — accept the currently shown suggestion" });
    ul.createEl("li", { text: "Esc — dismiss the suggestion" });
    ul.createEl("li", {
      text: "Ctrl/Cmd+Shift+Space — force a suggestion right now (bypasses trigger delay)",
    });
  }
}
