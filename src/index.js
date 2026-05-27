import 'dotenv/config';
import { Client, GatewayIntentBits, ActivityType, REST, Routes, SlashCommandBuilder, EmbedBuilder, Partials } from 'discord.js';
import { Ollama } from 'ollama';
import { Agent, fetch } from 'undici';

// ── Config ──────────────────────────────────────────────────────────────
if (!process.env.DISCORD_TOKEN) {
  console.error('❌  DISCORD_TOKEN is missing – copy .env.example to .env and fill it in.');
  process.exit(1);
}

const DISCORD_TOKEN = process.env.DISCORD_TOKEN;
const OLLAMA_HOST = process.env.OLLAMA_HOST;
const FAST_MODEL = process.env.FAST_MODEL;
const SMART_MODEL = process.env.SMART_MODEL;
const FAST_CTX = parseInt(process.env.FAST_CTX, 10);
const SMART_CTX = parseInt(process.env.SMART_CTX, 10);
const FAST_GPU_LAYERS = parseInt(process.env.FAST_GPU_LAYERS, 10);
const SMART_GPU_LAYERS = parseInt(process.env.SMART_GPU_LAYERS, 10);

const SYSTEM_PROMPT = process.env.SYSTEM_PROMPT;
const TLDR_PROMPT = process.env.TLDR_PROMPT;
const TRANSLATE_PROMPT = process.env.TRANSLATE_PROMPT;
const BANANA_REACTION_PROMPT = process.env.BANANA_REACTION_PROMPT;
const SUMMARY_REACTION_PROMPT = process.env.SUMMARY_REACTION_PROMPT;

const RESPONSE_TIMEOUT_MINUTES = parseInt(process.env.RESPONSE_TIMEOUT_MINUTES || '1', 10);
const RESPONSE_TIMEOUT_MS = RESPONSE_TIMEOUT_MINUTES * 60 * 1000;

const ollamaAgent = new Agent({
  headersTimeout: 0, // Disable timeout waiting for Ollama to load models & start responding
  bodyTimeout: 0,    // Disable timeout during long token streaming sessions
});

const ollamaClient = new Ollama({
  host: OLLAMA_HOST,
  fetch: (url, init) => fetch(url, { ...init, dispatcher: ollamaAgent }),
});

// ── Active Operations Tracker ──────────────────────────────────────────
const activeOperations = new Map(); // channelId -> { controller, username, abortedBy }

// ── Command definitions ─────────────────────────────────────────────────
const commands = [
  new SlashCommandBuilder()
    .setName('ask')
    .setDescription('Ask BananaBot anything')
    .addStringOption(opt =>
      opt.setName('prompt')
        .setDescription('Your question or message')
        .setRequired(true)
    )
    .addStringOption(opt =>
      opt.setName('model')
        .setDescription('Force a specific model (auto, fast, smart)')
        .addChoices(
          { name: 'Auto (Recommended)', value: 'auto' },
          { name: `Fast (${FAST_MODEL})`, value: 'fast' },
          { name: `Smart (${SMART_MODEL})`, value: 'smart' }
        )
    )
    .addBooleanOption(opt =>
      opt.setName('private')
        .setDescription('Hide the response from others? (Default: false)')
    )
    .setIntegrationTypes([0, 1])
    .setContexts([0, 1, 2]),
  new SlashCommandBuilder()
    .setName('translate')
    .setDescription('Translate text to another language')
    .addStringOption(opt =>
      opt.setName('text')
        .setDescription('Text to translate')
        .setRequired(true)
    )
    .addStringOption(opt =>
      opt.setName('language')
        .setDescription('Target language (e.g. French, Spanish, Japanese)')
        .setRequired(true)
    )
    .addBooleanOption(opt =>
      opt.setName('private')
        .setDescription('Hide the response from others? (Default: true)')
    )
    .setIntegrationTypes([0, 1])
    .setContexts([0, 1, 2]),
  new SlashCommandBuilder()
    .setName('help')
    .setDescription('Show all BananaBot commands and features')
    .setIntegrationTypes([0, 1])
    .setContexts([0, 1, 2]),
  new SlashCommandBuilder()
    .setName('tldr')
    .setDescription('Summarize the last N messages in this channel')
    .addIntegerOption(opt =>
      opt.setName('count')
        .setDescription('Number of messages to summarize (default: 15, max: 50)')
        .setMinValue(2)
        .setMaxValue(50)
    )
    .addBooleanOption(opt =>
      opt.setName('private')
        .setDescription('Hide the response from others? (Default: true)')
    )
    .setIntegrationTypes([0, 1])
    .setContexts([0, 1, 2]),
  new SlashCommandBuilder()
    .setName('ftg')
    .setDescription('Forget This Garbage — Cancel the ongoing operation in this channel')
    .setIntegrationTypes([0, 1])
    .setContexts([0, 1, 2]),
].map(cmd => cmd.toJSON());

async function registerGlobalCommands(clientId) {
  const rest = new REST({ version: '10' }).setToken(DISCORD_TOKEN);
  try {
    await rest.put(
      Routes.applicationCommands(clientId),
      { body: commands },
    );
    return true;
  } catch (err) {
    console.error(`   ❌ Global registration failed:`, err.message);
    return false;
  }
}

// ── Multi-model routing ─────────────────────────────────────────────────
const COMPLEX_PATTERNS = /\b(explain|how does|how do|why does|why do|compare|analyze|write|create|build|implement|debug|fix|refactor|code|script|program|function|class|algorithm|summarize|essay|translate|describe in detail|step by step|pros and cons|plan|architecture|philosophy|meaning|evaluate|criticize|theory|mathematics|physics|equation|regex)\b/i;

function pickModel(prompt) {
  if (prompt.length > 250) return SMART_MODEL;
  if (COMPLEX_PATTERNS.test(prompt)) return SMART_MODEL;
  if ((prompt.match(/[.!?]/g) || []).length > 3) return SMART_MODEL;
  return FAST_MODEL;
}

// ── Ollama chat ─────────────────────────────────────────────────────────
async function generateResponse(systemPrompt, userMessages, username, forceModel = null, onUpdate = null, signal = null) {
  let promptText = '';
  const messages = [{ role: 'system', content: systemPrompt }];

  if (Array.isArray(userMessages)) {
    messages.push(...userMessages);
    promptText = userMessages.length > 0 ? userMessages[userMessages.length - 1].content : '';
  } else {
    messages.push({ role: 'user', content: userMessages });
    promptText = userMessages;
  }

  const model = forceModel || pickModel(promptText);

  const isFast = model === FAST_MODEL;
  const options = {
    num_ctx: isFast ? FAST_CTX : SMART_CTX,
    num_gpu: isFast ? FAST_GPU_LAYERS : SMART_GPU_LAYERS,
  };

  const localClient = new Ollama({
    host: OLLAMA_HOST,
    fetch: (url, init) => fetch(url, { ...init, signal: signal || init.signal, dispatcher: ollamaAgent }),
  });

  const response = await localClient.chat({
    model,
    messages,
    think: false,
    options,
    stream: true,
  });

  let reply = '';
  let lastUpdate = Date.now();
  const startTime = Date.now();

  for await (const part of response) {
    if (Date.now() - startTime > RESPONSE_TIMEOUT_MS) {
      const minutesText = RESPONSE_TIMEOUT_MINUTES === 1 ? '1 minute' : `${RESPONSE_TIMEOUT_MINUTES} minutes`;
      reply += `\n\n⚠️ *(Response cut short: ${minutesText} limit reached)*`;
      break;
    }

    reply += part.message.content;

    if (onUpdate && Date.now() - lastUpdate > 1500) {
      const cleanReply = reply.replace(/<think>[\s\S]*?(?:<\/think>|$)/g, '').trim();
      if (cleanReply) {
        await onUpdate(cleanReply, model).catch(() => { });
        lastUpdate = Date.now();
      }
    }
  }

  reply = reply.replace(/<think>[\s\S]*?<\/think>/g, '').trim();

  const tag = model === FAST_MODEL ? '⚡' : '🧠';
  const logPrompt = typeof promptText === 'string' ? promptText : '';
  console.log(`${tag} [${username}] "${logPrompt.slice(0, 80).replace(/\n/g, ' ')}${logPrompt.length > 80 ? '...' : ''}"`);
  console.log(`  → ${model} (${reply.length} chars)`);

  return { reply, model };
}

// ── Discord client ──────────────────────────────────────────────────────
const client = new Client({
  intents: [
    GatewayIntentBits.Guilds,
    GatewayIntentBits.GuildMessages,
    GatewayIntentBits.GuildMessageReactions,
    GatewayIntentBits.MessageContent,
    GatewayIntentBits.DirectMessages,
    GatewayIntentBits.DirectMessageReactions,
  ],
  partials: [Partials.Channel, Partials.Message, Partials.Reaction],
});

client.once('clientReady', async () => {
  console.log(`🍌 BananaBot online as ${client.user.tag}`);
  console.log(`   ⚡ Fast : ${FAST_MODEL}`);
  console.log(`   🧠 Smart: ${SMART_MODEL}`);
  console.log(`   Ollama  : ${OLLAMA_HOST}`);
  client.user.setActivity('/help', { type: ActivityType.Listening });

  const guilds = client.guilds.cache;
  console.log(`   Clearing legacy guild commands and registering Global App Commands...`);
  const rest = new REST({ version: '10' }).setToken(DISCORD_TOKEN);
  for (const [guildId] of guilds) {
    try {
      await rest.put(Routes.applicationGuildCommands(client.user.id, guildId), { body: [] });
    } catch { }
  }

  const success = await registerGlobalCommands(client.user.id);
  if (success) console.log(`   ✅ Global (User App) commands registered successfully!`);
});

client.on('guildCreate', async (guild) => {
  console.log(`📥 Joined guild: ${guild.name}`);
  // Global commands automatically apply, no need to register per guild.
});

// ── @BananaBot Mention & DM Handler ───────────────────────────────────────
client.on('messageCreate', async (message) => {
  if (message.author.bot) return;

  const isDM = !message.guild || message.channel.isDMBased();
  const isMentioned = message.mentions.has(client.user);

  if (!isDM && !isMentioned) return;

  let prompt = message.content;
  if (isMentioned) {
    prompt = prompt.replace(new RegExp(`<@!?${client.user.id}>`, 'g'), '').trim();
  }

  if (!prompt) {
    prompt = "(The user pinged you without saying anything. Say hello or acknowledge them.)";
  } else if (prompt.length > 1000) {
    prompt = prompt.slice(0, 1000);
  }

  if (activeOperations.has(message.channelId)) {
    await message.reply("⚠️ There is already an ongoing operation in this channel. Use `/ftg` to cancel it first.").catch(() => {});
    return;
  }

  console.log(`[REQUEST] Mention/DM from ${message.author.tag}: ${prompt}`);

  await message.channel.sendTyping();
  const typingInterval = setInterval(() => message.channel.sendTyping(), 8000);

  let replyMessage = null;
  const controller = new AbortController();
  activeOperations.set(message.channelId, {
    controller,
    username: message.author.tag,
    abortedBy: null,
  });

  try {
    // Fetch recent messages for context
    const fetched = await message.channel.messages.fetch({ limit: 15 });
    const msgs = [...fetched.values()]
      .reverse()
      .filter(m => m.id !== message.id && m.content.trim())
      .slice(-10); // get last 10

    const userMessages = msgs.map(m => {
      let content = m.content;
      if (m.author.id === client.user.id) {
        content = content.replace(/\n-# (⚡|🧠).*$/g, '').trim();
      } else {
        content = `${m.author.displayName} said: ${content}`;
      }
      return {
        role: m.author.id === client.user.id ? 'assistant' : 'user',
        content
      };
    });

    userMessages.push({
      role: 'user',
      content: `${message.author.displayName} said: ${prompt}`
    });

    const selectedModel = pickModel(prompt);
    const { reply, model } = await generateResponse(
      SYSTEM_PROMPT,
      userMessages,
      message.author.tag,
      selectedModel,
      async (partialText, currentModel) => {
        if (!partialText.trim()) return;
        const full = partialText.slice(0, 1950);
        if (!replyMessage) {
          replyMessage = await message.reply(full).catch(() => { });
        } else {
          await replyMessage.edit(full).catch(() => { });
        }
      },
      controller.signal
    );

    const fullReply = reply + getMessageFooter(model);

    if (replyMessage) {
      if (fullReply.length <= 2000) {
        await replyMessage.edit(fullReply);
      } else {
        const chunks = splitMessage(reply, 1950);
        chunks[chunks.length - 1] += getMessageFooter(model);
        await replyMessage.edit(chunks[0]);
        for (let i = 1; i < chunks.length; i++) {
          await message.channel.send(chunks[i]);
        }
      }
    } else {
      if (fullReply.length <= 2000) {
        await message.reply(fullReply);
      } else {
        const chunks = splitMessage(reply, 1950);
        chunks[chunks.length - 1] += getMessageFooter(model);
        await message.reply(chunks[0]);
        for (let i = 1; i < chunks.length; i++) {
          await message.channel.send(chunks[i]);
        }
      }
    }
  } catch (err) {
    const op = activeOperations.get(message.channelId);
    const isAbort = err.name === 'AbortError' || err.message?.includes('aborted') || err.message?.includes('AbortError');
    if (isAbort && op && op.abortedBy) {
      const cancelMsg = `🗑️ **Forget This Garbage!** Operation cancelled by ${op.abortedBy}.`;
      if (replyMessage) {
        await replyMessage.edit(cancelMsg).catch(() => {});
      } else {
        await message.reply(cancelMsg).catch(() => {});
      }
    } else {
      console.error('Mention error:', err);
      await message.reply(ollamaErrorMsg(err));
    }
  } finally {
    activeOperations.delete(message.channelId);
    clearInterval(typingInterval);
  }
});

// ── Help embed ──────────────────────────────────────────────────────────
function buildHelpEmbed() {
  return new EmbedBuilder()
    .setColor(0xFFE135)
    .setTitle('🍌 BananaBot — Help')
    .setDescription('Your AI assistant powered by local LLMs via Ollama.')
    .addFields(
      {
        name: '💬 Commands',
        value: [
          '`/ask [prompt] [model] [private] [hide_prompt]` — Ask me anything. Public by default.',
          '`/tldr [count] [private]` — Summarize the last N messages. Private by default.',
          '`/translate [text] [language] [private]` — Translate text. Private by default.',
          '`/ftg` — Forget This Garbage. Cancel the ongoing operation in this channel.',
          '`/help` — This message.',
        ].join('\n'),
      },
      {
        name: '🗣️ Public Chat',
        value: 'Mention me `@BananaBot` in a channel to chat publicly! I will read the recent messages to understand the context.',
      },
      {
        name: '🍌/📝 Reactions',
        value: 'React with 🍌 on a message for a chaotic/funny response.\nReact with 📝 on a message to summarize the specific message.',
      }
    )
    .setFooter({ text: 'BananaBot • Powered by Ollama' });
}

// ── Slash command handler ───────────────────────────────────────────────
client.on('interactionCreate', async (interaction) => {
  if (!interaction.isChatInputCommand()) return;

  console.log(`[REQUEST] Slash command /${interaction.commandName} from ${interaction.user.tag}`);

  const { commandName } = interaction;

  if (commandName === 'ftg') {
    const channelId = interaction.channelId;
    const op = activeOperations.get(channelId);
    if (!op) {
      return interaction.reply({
        content: '⚠️ There is no ongoing operation in this channel.',
        flags: 64, // ephemeral
      });
    }

    op.abortedBy = interaction.user;
    op.controller.abort();

    return interaction.reply({
      content: '🗑️ **Forget This Garbage!** Cancelling the ongoing operation...',
      flags: 64, // ephemeral
    });
  }

  if (['ask', 'translate', 'tldr'].includes(commandName) && activeOperations.has(interaction.channelId)) {
    return interaction.reply({
      content: "⚠️ There is already an ongoing operation in this channel. Use `/ftg` to cancel it first.",
      flags: 64,
    });
  }

  if (commandName === 'tldr') {
    const count = interaction.options.getInteger('count') || 15;
    const isPrivate = interaction.options.getBoolean('private') !== false;
    const replyOptions = isPrivate ? { flags: 64 } : {};

    await interaction.deferReply(replyOptions);

    const controller = new AbortController();
    activeOperations.set(interaction.channelId, {
      controller,
      username: interaction.user.tag,
      abortedBy: null,
    });

    try {
      // Fetch recent messages from the channel
      const fetched = await interaction.channel.messages.fetch({ limit: count + 1 }); // +1 to skip the command itself
      const msgs = [...fetched.values()]
        .reverse()
        .filter(m => !m.author.bot && m.content.trim())
        .slice(0, count);

      if (msgs.length < 2) {
        activeOperations.delete(interaction.channelId);
        return interaction.editReply('⚠️ Not enough messages to summarize.');
      }

      const conversation = msgs
        .map(m => `${m.author.displayName}: ${m.content}`)
        .join('\n');

      const sysPrompt = TLDR_PROMPT;

      const { reply, model } = await generateResponse(
        sysPrompt,
        conversation,
        interaction.user.tag,
        SMART_MODEL,
        async (partialText, currentModel) => {
          if (!partialText.trim()) return;
          const embed = new EmbedBuilder()
            .setColor(0x2196F3)
            .setTitle(`📋 TL;DR — Last ${msgs.length} messages`)
            .setDescription(partialText.slice(0, 4096));
          await interaction.editReply({ embeds: [embed] }).catch(() => { });
        },
        controller.signal
      );

      const embed = new EmbedBuilder()
        .setColor(0x2196F3)
        .setTitle(`📋 TL;DR — Last ${msgs.length} messages`)
        .setDescription(reply.slice(0, 4096))
        .setFooter({ text: getFooterText(model, 'Summarized') });

      await interaction.editReply({ embeds: [embed] });
    } catch (err) {
      const op = activeOperations.get(interaction.channelId);
      const isAbort = err.name === 'AbortError' || err.message?.includes('aborted') || err.message?.includes('AbortError');
      if (isAbort && op && op.abortedBy) {
        const embed = new EmbedBuilder()
          .setColor(0xd32f2f)
          .setTitle('🗑️ Operation Cancelled')
          .setDescription(`Forget This Garbage! Operation cancelled by ${op.abortedBy}.`);
        await interaction.editReply({ embeds: [embed] }).catch(() => {});
      } else {
        console.error('TL;DR error:', err);
        await interaction.editReply(ollamaErrorMsg(err));
      }
    } finally {
      activeOperations.delete(interaction.channelId);
    }
  }

  if (commandName === 'help') {
    return interaction.reply({ embeds: [buildHelpEmbed()], flags: 64 });
  }

  if (commandName === 'ask') {
    let prompt = interaction.options.getString('prompt');
    if (prompt && prompt.length > 1000) {
      prompt = prompt.slice(0, 1000);
    }
    const modelChoice = interaction.options.getString('model');
    const isPrivate = interaction.options.getBoolean('private') == true; // defaults to false
    const replyOptions = isPrivate ? { flags: 64 } : {};

    await interaction.deferReply(replyOptions);

    const controller = new AbortController();
    activeOperations.set(interaction.channelId, {
      controller,
      username: interaction.user.tag,
      abortedBy: null,
    });

    try {
      let forceModel = null;
      if (modelChoice === 'fast') forceModel = FAST_MODEL;
      if (modelChoice === 'smart') forceModel = SMART_MODEL;

      const { reply, model } = await generateResponse(
        SYSTEM_PROMPT,
        prompt,
        interaction.user.tag,
        forceModel,
        async (partialText, currentModel) => {
          if (!partialText.trim()) return;
          const full = partialText.slice(0, 1950);
          await interaction.editReply(full).catch(() => { });
        },
        controller.signal
      );

      const fullReply = reply + getMessageFooter(model);

      if (fullReply.length <= 2000) {
        await interaction.editReply(fullReply);
      } else {
        const chunks = splitMessage(reply, 1950);
        chunks[chunks.length - 1] += getMessageFooter(model);
        await interaction.editReply(chunks[0]);
        for (let i = 1; i < chunks.length; i++) {
          await interaction.followUp({ content: chunks[i], ...replyOptions });
        }
      }
    } catch (err) {
      const op = activeOperations.get(interaction.channelId);
      const isAbort = err.name === 'AbortError' || err.message?.includes('aborted') || err.message?.includes('AbortError');
      if (isAbort && op && op.abortedBy) {
        await interaction.editReply(`🗑️ **Forget This Garbage!** Operation cancelled by ${op.abortedBy}.`).catch(() => {});
      } else {
        console.error('Ollama error:', err);
        await interaction.editReply(ollamaErrorMsg(err));
      }
    } finally {
      activeOperations.delete(interaction.channelId);
    }
  }

  if (commandName === 'translate') {
    let text = interaction.options.getString('text');
    if (text && text.length > 1000) {
      text = text.slice(0, 1000);
    }
    const language = interaction.options.getString('language');
    const isPrivate = interaction.options.getBoolean('private') !== false;
    const replyOptions = isPrivate ? { flags: 64 } : {};

    await interaction.deferReply(replyOptions);

    const controller = new AbortController();
    activeOperations.set(interaction.channelId, {
      controller,
      username: interaction.user.tag,
      abortedBy: null,
    });

    try {
      const { reply: translated, model } = await generateResponse(
        TRANSLATE_PROMPT.replace('{LANGUAGE}', language),
        text,
        interaction.user.tag,
        SMART_MODEL,
        async (partialText, currentModel) => {
          if (!partialText.trim()) return;
          const embed = new EmbedBuilder()
            .setColor(0x4CAF50)
            .setTitle(`🌐 Translation → ${language}`)
            .addFields(
              { name: 'Original', value: text.slice(0, 1024) },
              { name: `${language}`, value: partialText.slice(0, 1024) },
            );
          await interaction.editReply({ embeds: [embed] }).catch(() => { });
        },
        controller.signal
      );

      const embed = new EmbedBuilder()
        .setColor(0x4CAF50)
        .setTitle(`🌐 Translation → ${language}`)
        .addFields(
          { name: 'Original', value: text.slice(0, 1024) },
          { name: `${language}`, value: translated.slice(0, 1024) },
        )
        .setFooter({ text: getFooterText(model, 'Translation') });

      await interaction.editReply({ embeds: [embed] });
    } catch (err) {
      const op = activeOperations.get(interaction.channelId);
      const isAbort = err.name === 'AbortError' || err.message?.includes('aborted') || err.message?.includes('AbortError');
      if (isAbort && op && op.abortedBy) {
        const embed = new EmbedBuilder()
          .setColor(0xd32f2f)
          .setTitle('🗑️ Operation Cancelled')
          .setDescription(`Forget This Garbage! Operation cancelled by ${op.abortedBy}.`);
        await interaction.editReply({ embeds: [embed] }).catch(() => {});
      } else {
        console.error('Translate error:', err);
        await interaction.editReply(ollamaErrorMsg(err));
      }
    } finally {
      activeOperations.delete(interaction.channelId);
    }
  }
});

// ── 🍌/📝 Reactions ────────────────────────────────────────────────────────
client.on('messageReactionAdd', async (reaction, user) => {
  if (user.bot) return;

  const isBanana = reaction.emoji.name === '🍌';
  const isNotepad = reaction.emoji.name === '📝';
  if (!isBanana && !isNotepad) return;

  if (reaction.partial) {
    try { await reaction.fetch(); } catch { return; }
  }
  const message = reaction.message;
  if (message.partial) {
    try { await message.fetch(); } catch { return; }
  }

  if (!message.content.trim() && message.embeds.length === 0) return;

  if (isBanana && message.author.bot) return;

  if (activeOperations.has(message.channelId)) {
    return; // Ignore silently if there is already an active operation in this channel
  }

  let requestContent = message.content;
  if (requestContent.length > 1000) {
    requestContent = requestContent.slice(0, 1000);
  }

  console.log(`[REQUEST] Reaction ${reaction.emoji.name} from ${user.tag} on message: ${requestContent.substring(0, 50)}...`);

  await message.channel.sendTyping();
  const typingInterval = setInterval(() => message.channel.sendTyping(), 8000);

  let replyMessage = null;
  const controller = new AbortController();
  activeOperations.set(message.channelId, {
    controller,
    username: user.tag,
    abortedBy: null,
  });

  try {
    if (isBanana) {
      const sysPrompt = BANANA_REACTION_PROMPT;
      const { reply, model } = await generateResponse(
        sysPrompt,
        requestContent,
        user.tag,
        FAST_MODEL,
        async (partialText, currentModel) => {
          if (!partialText.trim()) return;
          const full = partialText.slice(0, 1950);
          if (!replyMessage) {
            replyMessage = await message.reply(full).catch(() => { });
          } else {
            await replyMessage.edit(full).catch(() => { });
          }
        },
        controller.signal
      );

      const fullReply = reply + getMessageFooter(model, `Reacted by ${user.displayName}`);
      await replyMessage.edit(fullReply);
    } else if (isNotepad) {
      const sysPrompt = SUMMARY_REACTION_PROMPT;

      const { reply, model } = await generateResponse(
        sysPrompt,
        requestContent,
        user.tag,
        FAST_MODEL,
        async (partialText, currentModel) => {
          if (!partialText.trim()) return;
          const embed = new EmbedBuilder()
            .setColor(0x2196F3)
            .setTitle(`📝 Message Summary`)
            .setDescription(partialText.slice(0, 4096));
          if (!replyMessage) {
            replyMessage = await message.reply({ embeds: [embed] }).catch(() => { });
          } else {
            await replyMessage.edit({ embeds: [embed] }).catch(() => { });
          }
        },
        controller.signal
      );

      const embed = new EmbedBuilder()
        .setColor(0x2196F3)
        .setTitle(`📝 Message Summary`)
        .setDescription(reply.slice(0, 4096))
        .setFooter({ text: getFooterText(model, `Requested by ${user.displayName}`) });

      await replyMessage.edit({ embeds: [embed] });
    }
  } catch (err) {
    const op = activeOperations.get(message.channelId);
    const isAbort = err.name === 'AbortError' || err.message?.includes('aborted') || err.message?.includes('AbortError');
    if (isAbort && op && op.abortedBy) {
      const cancelMsg = `🗑️ **Forget This Garbage!** Operation cancelled by ${op.abortedBy}.`;
      if (replyMessage) {
        await replyMessage.edit(cancelMsg).catch(() => {});
      } else {
        await message.reply(cancelMsg).catch(() => {});
      }
    } else {
      console.error('Reaction error:', err);
      await message.reply(ollamaErrorMsg(err));
    }
  } finally {
    activeOperations.delete(message.channelId);
    clearInterval(typingInterval);
  }
});

// ── Helpers ─────────────────────────────────────────────────────────────
function getFooterText(model, extraInfo = '') {
  const tag = model === FAST_MODEL ? '⚡' : '🧠';
  const base = `${tag} ${model}`;
  return extraInfo ? `${base} • ${extraInfo}` : base;
}

function getMessageFooter(model, extraInfo = '') {
  return `\n-# ${getFooterText(model, extraInfo)}`;
}

function ollamaErrorMsg(err) {
  const isConnectionError = err.code === 'ECONNREFUSED' || err.message?.includes('fetch');
  return isConnectionError
    ? `⚠️ Can't reach Ollama at \`${OLLAMA_HOST}\`. Is it running?`
    : `⚠️ Something went wrong: \`${err.message}\``;
}

function splitMessage(text, maxLength) {
  const chunks = [];
  while (text.length > 0) {
    if (text.length <= maxLength) {
      chunks.push(text);
      break;
    }
    let splitIndex = text.lastIndexOf('\n', maxLength);
    if (splitIndex === -1 || splitIndex < maxLength / 2) {
      splitIndex = text.lastIndexOf(' ', maxLength);
    }
    if (splitIndex === -1) {
      splitIndex = maxLength;
    }
    chunks.push(text.slice(0, splitIndex));
    text = text.slice(splitIndex).trimStart();
  }
  return chunks;
}

// ── Go ──────────────────────────────────────────────────────────────────
client.login(DISCORD_TOKEN);
