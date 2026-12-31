KIMODO INSTALLER

1. Copy this whole folder (about 17 GB) to the other PC, or open it from the network drive.
2. Double-click "Install Kimodo.bat".
3. Click Yes when Windows asks for permission. The rest runs by itself.
4. Install the add-on yourself, as below. The installer shows the exact paths when it is done.

Install the add-on (Blender 4.2 or newer)
1. Edit > Preferences > Get Extensions > arrow at the top right > Install from Disk.
   Choose the "kimodo-" zip with the highest number in C:\kimodo-addon\dist, for example kimodo-0.8.0.zip.
   Not one of the "kimodo_text_to_animation-" zips: those are old.
2. In the 3D Viewport press N, open the Kimodo tab and click Set Up Start Server.
3. Set Start Server File to C:\kimodo-addon\server\start_kimodo_server.bat
4. Click Start Server in the Kimodo tab.

What it does
- Installs Git, uv and Visual Studio Build Tools (C++) if they are missing, with winget.
  This accepts their license terms for you.
- Downloads the project from GitHub into C:\kimodo-addon.
- Creates the Python environment there and downloads its packages (about 5 GB).
- Copies the models from this folder, so no Hugging Face login is needed.
- Does not change Blender.

The PC needs Windows 10 or 11, Blender, an NVIDIA graphics card with a current driver, 32 GB of
memory (64 GB is better), about 30 GB of free disk space and internet.

Another folder: open a terminal here and run   & ".\Install Kimodo.bat" -InstallDir "D:\kimodo-addon"
If something stops, fix what the message says and run it again. Finished steps are not repeated.
Log file: %TEMP%\kimodo-install.log

The models have their own licenses (Meta Llama 3, NVIDIA Open Model License). Do not put this
folder on a public site.
