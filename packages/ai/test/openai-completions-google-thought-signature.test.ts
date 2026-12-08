import { Type } from "typebox";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { stream as streamOpenAICompletions } from "../src/api/openai-completions.ts";
import type { AssistantMessage, Model, Tool } from "../src/types.ts";
import { normalizeContext } from "../src/utils/transcript.ts";

const mockState = vi.hoisted(() => ({
	chunkSets: [] as unknown[][],
	payloads: [] as unknown[],
}));

vi.mock("openai", () => {
	class FakeOpenAI {
		chat = {
			completions: {
				create: (payload: unknown) => {
					mockState.payloads.push(payload);
					const chunks = mockState.chunkSets.shift() ?? [];
					const stream = {
						async *[Symbol.asyncIterator]() {
							for (const chunk of chunks) {
								yield chunk;
							}
						},
					};
					const result = Promise.resolve(stream) as Promise<typeof stream> & {
						withResponse: () => Promise<{ data: typeof stream; response: { status: number; headers: Headers } }>;
					};
					result.withResponse = async () => ({
						data: stream,
						response: { status: 200, headers: new Headers() },
					});
					return result;
				},
			},
		};
	}
	return { default: FakeOpenAI };
});

const weatherTool: Tool = {
	name: "getWeather",
	description: "Get the weather for a city",
	parameters: Type.Object({ city: Type.String() }),
};

const model: Model<"openai-completions"> = {
	id: "gemini-3-flash-preview",
	name: "Gemini 3 Flash",
	api: "openai-completions",
	provider: "google",
	baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 100_000,
	maxTokens: 4096,
};

const otherModel: Model<"openai-completions"> = { ...model, id: "gemini-2.5-flash", name: "Gemini 2.5 Flash" };

const signature = "AY89a195oqKDeacpuhqJPajkTmqK";

function chunk(delta: Record<string, unknown>, finishReason: string | null = null): unknown {
	return {
		id: "chatcmpl-test",
		model: model.id,
		choices: [{ index: 0, delta, finish_reason: finishReason }],
	};
}

function toolCall(index: number, id: string, city: string, thoughtSignature?: string): Record<string, unknown> {
	return {
		index,
		id,
		type: "function",
		function: { name: "getWeather", arguments: JSON.stringify({ city }) },
		...(thoughtSignature && { extra_content: { google: { thought_signature: thoughtSignature } } }),
	};
}

async function run(
	messages: AssistantMessage[] = [],
	target: Model<"openai-completions"> = model,
): Promise<AssistantMessage> {
	return await streamOpenAICompletions(target, normalizeContext({ messages, tools: [weatherTool] }), {
		apiKey: "test",
	}).result();
}

function replayedToolCalls(index: number): Array<Record<string, unknown>> {
	const messages = (mockState.payloads[index] as { messages: Array<Record<string, unknown>> }).messages;
	const assistant = messages.find((message) => message.role === "assistant");
	return assistant?.tool_calls as Array<Record<string, unknown>>;
}

describe("openai-completions Google thought signature", () => {
	beforeEach(() => {
		mockState.chunkSets = [];
		mockState.payloads = [];
	});

	it("keeps the signature of a tool call that arrives in one chunk and sends it back", async () => {
		mockState.chunkSets = [
			[chunk({ role: "assistant", tool_calls: [toolCall(0, "call_1", "London", signature)] }, "tool_calls")],
			[chunk({ content: "12C and raining" }, "stop")],
		];

		const assistantMessage = await run();
		expect(assistantMessage.content).toEqual([
			{
				type: "toolCall",
				id: "call_1",
				name: "getWeather",
				arguments: { city: "London" },
				thoughtSignature: signature,
			},
		]);

		await run([assistantMessage]);
		expect(replayedToolCalls(1)).toEqual([
			{
				id: "call_1",
				type: "function",
				function: { name: "getWeather", arguments: '{"city":"London"}' },
				extra_content: { google: { thought_signature: signature } },
			},
		]);
	});

	it("keeps the signature of a tool call streamed over several deltas", async () => {
		mockState.chunkSets = [
			[
				chunk({
					tool_calls: [
						{
							index: 0,
							id: "call_1",
							type: "function",
							function: { name: "getWeather", arguments: '{"ci' },
							extra_content: { google: { thought_signature: signature } },
						},
					],
				}),
				chunk({ tool_calls: [{ index: 0, function: { arguments: 'ty":"London"}' } }] }),
				chunk({}, "tool_calls"),
			],
		];

		const assistantMessage = await run();
		expect(assistantMessage.content[0]).toMatchObject({
			arguments: { city: "London" },
			thoughtSignature: signature,
		});
	});

	it("sends the signature only on the parallel tool call that carried it", async () => {
		mockState.chunkSets = [
			[
				chunk({
					tool_calls: [toolCall(0, "call_1", "Paris", signature), toolCall(1, "call_2", "London")],
				}),
				chunk({}, "tool_calls"),
			],
			[chunk({ content: "ok" }, "stop")],
		];

		await run([await run()]);
		const [first, second] = replayedToolCalls(1);
		expect(first.extra_content).toEqual({ google: { thought_signature: signature } });
		expect(second).not.toHaveProperty("extra_content");
	});

	it("does not send the signature to a different model", async () => {
		mockState.chunkSets = [
			[chunk({ tool_calls: [toolCall(0, "call_1", "London", signature)] }, "tool_calls")],
			[chunk({ content: "ok" }, "stop")],
		];

		await run([await run()], otherModel);
		expect(replayedToolCalls(1)[0]).not.toHaveProperty("extra_content");
	});

	it("does not send a legacy reasoning_details value as a signature", async () => {
		const reasoningDetail = { type: "reasoning.encrypted", id: "call_1", data: "encrypted" };
		mockState.chunkSets = [
			[chunk({ tool_calls: [toolCall(0, "call_1", "London")] }, "tool_calls")],
			[chunk({ content: "ok" }, "stop")],
		];

		const assistantMessage = await run();
		const [block] = assistantMessage.content;
		if (block.type !== "toolCall") throw new Error("Expected tool call");
		block.thoughtSignature = JSON.stringify(reasoningDetail);

		await run([assistantMessage]);
		const messages = (mockState.payloads[1] as { messages: Array<Record<string, unknown>> }).messages;
		expect(messages.find((message) => message.role === "assistant")?.reasoning_details).toEqual([reasoningDetail]);
		expect(replayedToolCalls(1)[0]).not.toHaveProperty("extra_content");
	});
});
