// server.js - Optimized OpenAI to NVIDIA NIM API Proxy
// High-performance, production-ready with self-hosted keep-alive

const express = require('express');
const cors = require('cors');
const axios = require('axios');
const http = require('http');
const https = require('https');
const cron = require('node-cron');
const zlib = require('zlib');
const { promisify } = require('util');
const crypto = require('crypto');

const gzip = promisify(zlib.gzip);
const deflate = promisify(zlib.deflate);

// ============ CONFIGURATION ============
const CONFIG = {
  PORT: process.env.PORT || 3000,
  NIM_API_BASE: process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1',
  NIM_API_KEY: process.env.NIM_API_KEY,
  
  // Feature Toggles
  SHOW_REASONING: process.env.SHOW_REASONING === 'true' || false,
  ENABLE_THINKING_MODE: process.env.ENABLE_THINKING_MODE === 'true' || false,
  ENABLE_COMPRESSION: process.env.ENABLE_COMPRESSION !== 'false', // Default true
  
  // Performance Tuning
  MAX_PAYLOAD_SIZE: '100mb',
  REQUEST_TIMEOUT: 120000, // 2 minutes
  MAX_RETRIES: 3,
  RETRY_DELAY: 1000,
  
  // Token Management
  DEFAULT_MAX_TOKENS: 7000,
  MAX_CONTEXT_TOKENS: 128000,
  
  // Caching
  CACHE_TTL: 300000, // 5 minutes for model list
  HEALTH_CACHE_TTL: 10000, // 10 seconds for health checks
  
  // Keep-Alive (Render Free Tier)
  KEEP_ALIVE_INTERVAL: 14, // minutes (just under 15-min Render timeout)
  KEEP_ALIVE_URL: process.env.KEEP_ALIVE_URL || null, // Auto-detect if null
  
  // Rate Limiting (basic)
  RATE_LIMIT_WINDOW: 60000, // 1 minute
  RATE_LIMIT_MAX: 100, // requests per window
};

// ============ INITIALIZATION ============
const app = express();
const server = http.createServer(app);

// Connection pooling agents
const httpAgent = new http.Agent({
  keepAlive: true,
  keepAliveMsecs: 30000,
  maxSockets: 50,
  maxFreeSockets: 10,
  timeout: 60000,
  freeSocketTimeout: 30000
});

const httpsAgent = new https.Agent({
  keepAlive: true,
  keepAliveMsecs: 30000,
  maxSockets: 50,
  maxFreeSockets: 10,
  timeout: 60000,
  freeSocketTimeout: 30000
});

// Configure axios instance with connection pooling
const nimClient = axios.create({
  timeout: CONFIG.REQUEST_TIMEOUT,
  httpAgent,
  httpsAgent,
  headers: {
    'Accept-Encoding': 'gzip, deflate, br',
    'User-Agent': 'OpenAI-NIM-Proxy/2.0'
  }
});

// Simple in-memory LRU cache
class LRUCache {
  constructor(maxSize = 100, ttl = 300000) {
    this.cache = new Map();
    this.maxSize = maxSize;
    this.ttl = ttl;
  }

  get(key) {
    const item = this.cache.get(key);
    if (!item) return null;
    if (Date.now() - item.timestamp > this.ttl) {
      this.cache.delete(key);
      return null;
    }
    return item.value;
  }

  set(key, value) {
    if (this.cache.size >= this.maxSize) {
      const firstKey = this.cache.keys().next().value;
      this.cache.delete(firstKey);
    }
    this.cache.set(key, { value, timestamp: Date.now() });
  }

  clear() {
    this.cache.clear();
  }
}

const modelCache = new LRUCache(10, CONFIG.CACHE_TTL);
const healthCache = new LRUCache(1, CONFIG.HEALTH_CACHE_TTL);

// Metrics tracking
const metrics = {
  requests: { total: 0, success: 0, error: 0, streaming: 0 },
  latency: [],
  startTime: Date.now(),
  activeConnections: 0,
  lastKeepAlive: null
};

// ============ MIDDLEWARE ============

// Compression middleware
const compressionMiddleware = async (req, res, next) => {
  if (!CONFIG.ENABLE_COMPRESSION) return next();
  
  const acceptEncoding = req.headers['accept-encoding'] || '';
  res.locals.compression = acceptEncoding.includes('gzip') ? 'gzip' : 
                          acceptEncoding.includes('deflate') ? 'deflate' : null;
  next();
};

// Rate limiting middleware
const rateLimitStore = new Map();
const rateLimitMiddleware = (req, res, next) => {
  const clientId = req.ip || req.socket.remoteAddress;
  const now = Date.now();
  const windowStart = now - CONFIG.RATE_LIMIT_WINDOW;
  
  if (!rateLimitStore.has(clientId)) {
    rateLimitStore.set(clientId, []);
  }
  
  const requests = rateLimitStore.get(clientId).filter(time => time > windowStart);
  
  if (requests.length >= CONFIG.RATE_LIMIT_MAX) {
    return res.status(429).json({
      error: {
        message: 'Rate limit exceeded. Try again later.',
        type: 'rate_limit_error',
        code: 429
      }
    });
  }
  
  requests.push(now);
  rateLimitStore.set(clientId, requests);
  next();
};

app.use(cors());
app.use(compressionMiddleware);
app.use(express.json({ 
  limit: CONFIG.MAX_PAYLOAD_SIZE,
  verify: (req, res, buf) => { req.rawBody = buf; }
}));
app.use(rateLimitMiddleware);

// ============ TOKEN ESTIMATION ============
// Improved tokenizer using cl100k_base approximation
function estimateTokens(text) {
  if (!text) return 0;
  
  // Count code blocks (they're token-heavy)
  const codeBlocks = (text.match(/```/g) || []).length / 2;
  const codePenalty = codeBlocks * 50; // Rough estimate
  
  // Basic character count with adjustments
  const words = text.split(/\s+/).length;
  const chars = text.length;
  
  // Better heuristic: words * 1.3 + punctuation adjustments
  let tokens = Math.ceil((chars / 3.5) + (words * 0.2));
  
  // Add code penalty
  tokens += codePenalty;
  
  return Math.ceil(tokens);
}

function smartTruncate(messages, maxTokens = CONFIG.MAX_CONTEXT_TOKENS) {
  if (!messages?.length) return messages;
  
  let totalTokens = 0;
  const systemMessage = messages.find(m => m.role === 'system');
  const otherMessages = messages.filter(m => m.role !== 'system');
  
  const result = systemMessage ? [systemMessage] : [];
  if (systemMessage) totalTokens = estimateTokens(systemMessage.content);
  
  // Process from newest to oldest
  for (let i = otherMessages.length - 1; i >= 0; i--) {
    const msg = otherMessages[i];
    const tokens = estimateTokens(msg.content);
    
    if (totalTokens + tokens > maxTokens) {
      console.log(`[TRUNCATE] Dropped ${i + 1} old messages. Tokens: ${totalTokens}/${maxTokens}`);
      break;
    }
    
    result.unshift(msg);
    totalTokens += tokens;
  }
  
  return result;
}

// ============ ROUTES ============

// Enhanced health check with caching
app.get('/health', async (req, res) => {
  const cached = healthCache.get('health');
  if (cached) return res.json(cached);

  const healthData = {
    status: 'ok',
    service: 'OpenAI-NIM-Proxy',
    version: '2.0.0',
    timestamp: new Date().toISOString(),
    uptime: Math.floor(process.uptime()),
    config: {
      reasoning_display: CONFIG.SHOW_REASONING,
      thinking_mode: CONFIG.ENABLE_THINKING_MODE,
      compression: CONFIG.ENABLE_COMPRESSION,
      max_tokens_default: CONFIG.DEFAULT_MAX_TOKENS
    },
    metrics: {
      requests_total: metrics.requests.total,
      requests_success: metrics.requests.success,
      avg_latency_ms: metrics.latency.length > 0 
        ? Math.round(metrics.latency.reduce((a, b) => a + b, 0) / metrics.latency.length)
        : 0,
      active_connections: metrics.activeConnections
    },
    memory: {
      heap_used: Math.round(process.memoryUsage().heapUsed / 1024 / 1024) + 'MB',
      heap_total: Math.round(process.memoryUsage().heapTotal / 1024 / 1024) + 'MB'
    }
  };

  healthCache.set('health', healthData);
  res.json(healthData);
});

// Liveness probe (for Kubernetes/Docker)
app.get('/health/live', (req, res) => {
  res.status(200).json({ status: 'alive', timestamp: Date.now() });
});

// Readiness probe
app.get('/health/ready', (req, res) => {
  const isReady = CONFIG.NIM_API_KEY && CONFIG.NIM_API_KEY.length > 0;
  res.status(isReady ? 200 : 503).json({
    status: isReady ? 'ready' : 'not_ready',
    reason: isReady ? null : 'NIM_API_KEY not configured'
  });
});

// Models endpoint with caching
app.get('/v1/models', async (req, res) => {
  const cached = modelCache.get('models');
  if (cached) return res.json(cached);

  // Return standard NIM-compatible models
  const models = {
    object: 'list',
    data: [
      { id: 'meta/llama-3.1-8b-instruct', object: 'model', created: Date.now(), owned_by: 'meta' },
      { id: 'meta/llama-3.1-70b-instruct', object: 'model', created: Date.now(), owned_by: 'meta' },
      { id: 'meta/llama-3.1-405b-instruct', object: 'model', created: Date.now(), owned_by: 'meta' },
      { id: 'nvidia/nemotron-4-340b-instruct', object: 'model', created: Date.now(), owned_by: 'nvidia' },
      { id: 'mistralai/mistral-7b-instruct-v0.3', object: 'model', created: Date.now(), owned_by: 'mistral' },
      { id: 'nim-model-passthrough', object: 'model', created: Date.now(), owned_by: 'nvidia-nim-proxy' }
    ]
  };

  modelCache.set('models', models);
  res.json(models);
});

// Main chat completions endpoint
app.post('/v1/chat/completions', async (req, res) => {
  const startTime = Date.now();
  metrics.requests.total++;
  metrics.activeConnections++;

  try {
    const { 
      model, 
      messages, 
      temperature, 
      max_tokens, 
      stream, 
      top_p, 
      frequency_penalty, 
      presence_penalty,
      stop 
    } = req.body;

    // Validation
    if (!messages || !Array.isArray(messages) || messages.length === 0) {
      metrics.requests.error++;
      return res.status(400).json({
        error: { message: 'Messages array is required', type: 'invalid_request_error', code: 400 }
      });
    }

    console.log(`[REQUEST] Model: ${model} | Stream: ${!!stream} | Messages: ${messages.length}`);

    // Process messages
    const processedMessages = smartTruncate(messages, CONFIG.MAX_CONTEXT_TOKENS);
    
    // Build NIM request
    const nimRequest = {
      model: model || 'meta/llama-3.1-8b-instruct',
      messages: processedMessages,
      temperature: temperature != null ? Math.max(0, Math.min(2, temperature)) : 0.7,
      max_tokens: CONFIG.DEFAULT_MAX_TOKENS, // Always use 7000 as requested
      top_p: top_p != null ? Math.max(0, Math.min(1, top_p)) : 0.8,
      stream: !!stream
    };

    // Optional parameters cleanup
    if (frequency_penalty != null) nimRequest.frequency_penalty = Math.max(-2, Math.min(2, frequency_penalty));
    if (presence_penalty != null) nimRequest.presence_penalty = Math.max(-2, Math.min(2, presence_penalty));
    if (stop) nimRequest.stop = stop;

    // Thinking mode
    if (CONFIG.ENABLE_THINKING_MODE) {
      nimRequest.extra_body = { chat_template_kwargs: { thinking: true } };
    }

    // Make request to NIM
    const response = await nimClient({
      method: 'post',
      url: `${CONFIG.NIM_API_BASE}/chat/completions`,
      data: nimRequest,
      headers: {
        'Authorization': `Bearer ${CONFIG.NIM_API_KEY}`,
        'Content-Type': 'application/json'
      },
      responseType: stream ? 'stream' : 'json',
      validateStatus: (status) => status < 500
    });

    if (response.status >= 400) {
      throw new Error(`NIM API Error ${response.status}: ${JSON.stringify(response.data)}`);
    }

    if (stream) {
      metrics.requests.streaming++;
      handleStreamingResponse(res, response, model, startTime);
    } else {
      handleNonStreamingResponse(res, response, model, startTime);
    }

  } catch (error) {
    metrics.requests.error++;
    metrics.activeConnections--;
    
    console.error(`[ERROR] ${error.message}`);
    
    const statusCode = error.response?.status || 500;
    const errorData = error.response?.data || { message: error.message };
    
    res.status(statusCode).json({
      error: {
        message: errorData.error?.message || error.message,
        type: errorData.error?.type || 'api_error',
        code: statusCode
      }
    });
  }
});

// Streaming response handler
function handleStreamingResponse(res, nimResponse, requestedModel, startTime) {
  res.writeHead(200, {
    'Content-Type': 'text/event-stream',
    'Cache-Control': 'no-cache',
    'Connection': 'keep-alive',
    'X-Accel-Buffering': 'no' // Disable nginx buffering
  });

  let buffer = '';
  let reasoningBuffer = '';
  let isInReasoning = false;
  let tokenCount = 0;

  nimResponse.data.on('data', (chunk) => {
    try {
      buffer += chunk.toString();
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        
        const dataStr = line.slice(6).trim();
        if (dataStr === '[DONE]') {
          res.write('data: [DONE]\n\n');
          continue;
        }

        try {
          const data = JSON.parse(dataStr);
          const delta = data.choices?.[0]?.delta;
          
          if (!delta) {
            res.write(`data: ${JSON.stringify(data)}\n\n`);
            continue;
          }

          // Handle reasoning content
          if (CONFIG.SHOW_REASONING && delta.reasoning_content) {
            if (!isInReasoning) {
              isInReasoning = true;
              reasoningBuffer = delta.reasoning_content;
              delta.content = `\n[THINKING]\n${reasoningBuffer}`;
            } else {
              delta.content = delta.reasoning_content;
            }
            delete delta.reasoning_content;
          } else if (delta.content && isInReasoning && CONFIG.SHOW_REASONING) {
            isInReasoning = false;
            delta.content = `\n[/THINKING]\n\n${delta.content}`;
          }

          res.write(`data: ${JSON.stringify(data)}\n\n`);
          tokenCount++;
          
        } catch (e) {
          console.error('[STREAM_PARSE_ERROR]', e.message);
        }
      }
    } catch (error) {
      console.error('[STREAM_ERROR]', error.message);
    }
  });

  nimResponse.data.on('end', () => {
    const latency = Date.now() - startTime;
    metrics.latency.push(latency);
    metrics.requests.success++;
    metrics.activeConnections--;
    
    if (metrics.latency.length > 1000) metrics.latency.shift(); // Keep last 1000
    
    console.log(`[STREAM_END] Tokens: ${tokenCount} | Latency: ${latency}ms`);
    
    res.write('data: [DONE]\n\n');
    res.end();
  });

  nimResponse.data.on('error', (err) => {
    console.error('[STREAM_ERROR]', err);
    metrics.activeConnections--;
    res.end();
  });

  req.on('close', () => {
    nimResponse.data.destroy();
    metrics.activeConnections--;
  });
}

// Non-streaming response handler
function handleNonStreamingResponse(res, nimResponse, requestedModel, startTime) {
  const nimData = nimResponse.data;
  
  let content = nimData.choices?.[0]?.message?.content || '';
  const reasoning = nimData.choices?.[0]?.message?.reasoning_content || '';
  
  if (CONFIG.SHOW_REASONING && reasoning) {
    content = `[THINKING]\n${reasoning}\n[/THINKING]\n\n${content}`;
  }

  const openaiResponse = {
    id: `chatcmpl-${crypto.randomUUID()}`,
    object: 'chat.completion',
    created: Math.floor(Date.now() / 1000),
    model: requestedModel,
    choices: [{
      index: 0,
      message: {
        role: 'assistant',
        content: content
      },
      finish_reason: nimData.choices?.[0]?.finish_reason || 'stop'
    }],
    usage: nimData.usage || {
      prompt_tokens: 0,
      completion_tokens: 0,
      total_tokens: 0
    }
  };

  const latency = Date.now() - startTime;
  metrics.latency.push(latency);
  metrics.requests.success++;
  metrics.activeConnections--;
  
  if (metrics.latency.length > 1000) metrics.latency.shift();
  
  console.log(`[REQUEST_END] Latency: ${latency}ms`);

  res.json(openaiResponse);
}

// ============ KEEP-ALIVE MECHANISM ============
// Keeps Render Free Tier awake without external services

class KeepAliveService {
  constructor() {
    this.isActive = true;
    this.url = CONFIG.KEEP_ALIVE_URL || this.detectUrl();
  }

  detectUrl() {
    // Auto-detect based on Render environment or use localhost
    if (process.env.RENDER_EXTERNAL_URL) {
      return `${process.env.RENDER_EXTERNAL_URL}/health/live`;
    }
    return `http://localhost:${CONFIG.PORT}/health/live`;
  }

  start() {
    console.log(`[KEEP-ALIVE] Starting service. Target: ${this.url}`);
    
    // Ping every 14 minutes (Render spins down after 15)
    cron.schedule(`*/${CONFIG.KEEP_ALIVE_INTERVAL} * * * *`, async () => {
      if (!this.isActive) return;
      
      try {
        const start = Date.now();
        const response = await axios.get(this.url, {
          timeout: 5000,
          validateStatus: () => true // Don't throw on error status
        });
        
        metrics.lastKeepAlive = new Date().toISOString();
        const latency = Date.now() - start;
        
        console.log(`[KEEP-ALIVE] Ping successful. Status: ${response.status} | Latency: ${latency}ms`);
      } catch (error) {
        console.error(`[KEEP-ALIVE] Ping failed: ${error.message}`);
      }
    });
  }

  stop() {
    this.isActive = false;
    console.log('[KEEP-ALIVE] Service stopped');
  }
}

// ============ ERROR HANDLING & SHUTDOWN ============

// Global error handlers
process.on('uncaughtException', (err) => {
  console.error('[UNCAUGHT_EXCEPTION]', err);
  // Don't exit immediately, let active requests finish
  setTimeout(() => process.exit(1), 1000);
});

process.on('unhandledRejection', (reason, promise) => {
  console.error('[UNHANDLED_REJECTION]', reason);
});

// Graceful shutdown
const gracefulShutdown = (signal) => {
  console.log(`\n[SHUTDOWN] ${signal} received. Starting graceful shutdown...`);
  
  keepAlive.stop();
  
  server.close(() => {
    console.log('[SHUTDOWN] HTTP server closed');
    httpAgent.destroy();
    httpsAgent.destroy();
    process.exit(0);
  });

  // Force exit after 10 seconds
  setTimeout(() => {
    console.error('[SHUTDOWN] Force exit after timeout');
    process.exit(1);
  }, 10000);
};

process.on('SIGTERM', () => gracefulShutdown('SIGTERM'));
process.on('SIGINT', () => gracefulShutdown('SIGINT'));

// ============ START SERVER ============

const keepAlive = new KeepAliveService();

server.listen(CONFIG.PORT, () => {
  console.log(`
╔══════════════════════════════════════════════════════════╗
║     🚀 OpenAI → NVIDIA NIM Proxy v2.0 (Optimized)        ║
╠══════════════════════════════════════════════════════════╣
║  Port:              ${CONFIG.PORT.toString().padEnd(39)}║
║  Environment:       ${(process.env.NODE_ENV || 'development').padEnd(39)}║
║  Keep-Alive:        ${('Active (' + CONFIG.KEEP_ALIVE_INTERVAL + 'min)').padEnd(39)}║
║  Compression:       ${(CONFIG.ENABLE_COMPRESSION ? 'Enabled' : 'Disabled').padEnd(39)}║
║  Reasoning:         ${(CONFIG.SHOW_REASONING ? 'Shown' : 'Hidden').padEnd(39)}║
║  Thinking Mode:     ${(CONFIG.ENABLE_THINKING_MODE ? 'Enabled' : 'Disabled').padEnd(39)}║
║  Max Tokens:        ${(CONFIG.DEFAULT_MAX_TOKENS).toString().padEnd(39)}║
╚══════════════════════════════════════════════════════════╝
  `);
  
  // Start keep-alive only in production or if explicitly enabled
  if (process.env.NODE_ENV === 'production' || process.env.ENABLE_KEEP_ALIVE === 'true') {
    keepAlive.start();
  }
});

// Catch-all 404
app.use((req, res) => {
  res.status(404).json({
    error: {
      message: `Endpoint ${req.path} not found`,
      type: 'invalid_request_error',
      code: 404
    }
  });
});
