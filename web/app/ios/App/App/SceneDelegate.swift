import UIKit
import Capacitor

class SceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?

    func scene(_ scene: UIScene, willConnectTo session: UISceneSession, options connectionOptions: UIScene.ConnectionOptions) {
        guard let windowScene = scene as? UIWindowScene else { return }

        window = UIWindow(windowScene: windowScene)
        window?.rootViewController = CAPBridgeViewController()
        window?.makeKeyAndVisible()

        // A solid strip behind the clock and battery icons. The page has its own (extras.css), but iOS slides the
        // whole page up for the keyboard and that one slides with it. Color is --bg in client/style.css.
        if let w = window {
            let bar = UIView()
            bar.backgroundColor = UIColor(red: 0x16 / 255.0, green: 0x16 / 255.0, blue: 0x1c / 255.0, alpha: 1)
            bar.isUserInteractionEnabled = false
            bar.translatesAutoresizingMaskIntoConstraints = false
            w.addSubview(bar)
            NSLayoutConstraint.activate([
                bar.topAnchor.constraint(equalTo: w.topAnchor), bar.leadingAnchor.constraint(equalTo: w.leadingAnchor),
                bar.trailingAnchor.constraint(equalTo: w.trailingAnchor), bar.bottomAnchor.constraint(equalTo: w.safeAreaLayoutGuide.topAnchor),
            ])
        }

        SceneDelegateProxy.shared.scene(scene, willConnectTo: session, options: connectionOptions)
    }

    func scene(_ scene: UIScene, openURLContexts URLContexts: Set<UIOpenURLContext>) {
        SceneDelegateProxy.shared.scene(scene, openURLContexts: URLContexts)
    }

    func scene(_ scene: UIScene, continue userActivity: NSUserActivity) {
        SceneDelegateProxy.shared.scene(scene, continue: userActivity)
    }
}
