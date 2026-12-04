import discord
from discord.ext import commands
import logging
from dotenv import load_dotenv
import os
from prompt_gemini import chat_gemini_async

load_dotenv()
token = os.getenv('DISCORD_TOKEN')
owner_id = int(os.getenv('OWNER_ID'))

handler = logging.FileHandler(filename='discord.log', encoding='utf-8', mode='w')
intents = discord.Intents.default()
intents.message_content = True
intents.members = True

bot = commands.Bot(command_prefix='!', intents=intents)


@bot.event
async def on_ready():
    print(f"We are ready to go in, {bot.user.name}")

@bot.event
async def on_message(message):
    # Ignore the bot's own messages
    if message.author == bot.user:
        return

    # Let !commands go to the command handler instead of Gemini
    if message.content.startswith(bot.command_prefix):
        await bot.process_commands(message)
        return

    # Send whatever the owner writes to Gemini and reply with its answer
    if message.author.id == owner_id and message.content.strip():
        async with message.channel.typing():
            try:
                reply = await chat_gemini_async(message.channel.id, message.content)
            except Exception as e:
                logging.exception("Gemini request failed")
                await message.channel.send(f"Sorry, something went wrong talking to Gemini: {e}")
                return

        if not reply.strip():
            reply = "(Gemini returned an empty response)"

        # Discord messages are capped at 2000 characters, so send in chunks
        for i in range(0, len(reply), 2000):
            await message.channel.send(reply[i:i + 2000])



bot.run(token, log_handler=handler, log_level=logging.DEBUG)